"""Trains the item detector on the collected images (CPU is enough).

    ros2 run shelf_pick_perception train_detector --epochs 10
Fine-tuning an existing model with extra data (how v2 was made):
    ros2 run shelf_pick_perception train_detector \
        --data ~/shelf_pick_data/train ~/shelf_pick_data/train_close \
        --init-model ~/shelf_pick_data/models/detector.pt \
        --out ~/shelf_pick_data/models/detector_v2.pt --epochs 5 --lr 0.005
Each epoch shows every image once with small random changes (flip, brightness)
and prints the average loss. The model is saved at the end.
"""

import argparse
import json
import os
import random
import time

import numpy as np
from PIL import Image

from shelf_pick_perception.detector import build_model, save_model


def load_split(data_dir):
    with open(os.path.join(data_dir, 'labels.json')) as f:
        meta = json.load(f)
    return meta['classes'], meta['samples']


def to_tensors(sample, data_dir, classes, augment, rng):
    data_dir = sample.get('_dir', data_dir)
    import torch
    img = np.array(Image.open(os.path.join(data_dir, 'images', sample['file'])).convert('RGB'))
    boxes = np.array(sample['boxes'], dtype=np.float32).reshape(-1, 4)
    labels = np.array([classes.index(n) + 1 for n in sample['labels']], dtype=np.int64)
    if augment:
        if rng.random() < 0.5:                       # mirror left-right
            img = img[:, ::-1]
            w = img.shape[1]
            boxes = boxes[:, [2, 1, 0, 3]].copy()
            boxes[:, 0], boxes[:, 2] = w - boxes[:, 0], w - boxes[:, 2]
        gain = rng.uniform(0.75, 1.25)               # brightness
        img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
    target = {'boxes': torch.from_numpy(boxes), 'labels': torch.from_numpy(labels)}
    return t, target


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', nargs='+', default=[os.path.expanduser('~/shelf_pick_data/train')],
                    help='one or more dataset folders (each with labels.json)')
    ap.add_argument('--init-model', default=None,
                    help='start from this trained model (fine-tuning) instead of COCO weights')
    ap.add_argument('--out', default=os.path.expanduser('~/shelf_pick_data/models/detector.pt'))
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--threads', type=int, default=0, help='CPU threads (0 = PyTorch default)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-pretrained', action='store_true',
                    help='start from random weights (only for offline smoke tests)')
    args = ap.parse_args()

    import torch
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    classes, samples = None, []
    for d in args.data:
        c, smp = load_split(d)
        if classes is not None and c != classes:
            raise SystemExit(f'class list in {d} {c} differs from {classes}')
        classes = c
        for x in smp:
            x['_dir'] = d
        print(f'  {d}: {len(smp)} images')
        samples += smp
    samples = [s for s in samples if s['boxes']]
    print(f'{len(samples)} training images, classes: {classes}')

    if args.init_model:
        from shelf_pick_perception.detector import load_model
        model, ckpt_classes = load_model(args.init_model)
        if ckpt_classes[1:] != classes:
            raise SystemExit(f'{args.init_model} has classes {ckpt_classes[1:]}, data has {classes}')
        print(f'fine-tuning from {args.init_model}')
    else:
        model = build_model(len(classes) + 1, pretrained=not args.no_pretrained)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.epochs * 2 // 3), gamma=0.1)

    t0 = time.monotonic()
    for epoch in range(args.epochs):
        rng.shuffle(samples)
        total, n = 0.0, 0
        for i in range(0, len(samples), args.batch):
            batch = [to_tensors(s, s['_dir'], classes, True, rng) for s in samples[i:i + args.batch]]
            images, targets = [b[0] for b in batch], [b[1] for b in batch]
            losses = model(images, targets)
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            n += 1
        sched.step()
        print(f'epoch {epoch + 1}/{args.epochs}  loss {total / max(n, 1):.4f}  '
              f'({(time.monotonic() - t0) / 60:.1f} min so far)', flush=True)

    save_model(model, ['__background__'] + classes, args.out)
    print(f'saved model to {args.out}')


if __name__ == '__main__':
    main()
