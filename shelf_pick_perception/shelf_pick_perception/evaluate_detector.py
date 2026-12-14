"""Scores the trained detector on held-out test images.

    ros2 run shelf_pick_perception evaluate_detector --model <model.pt> --data <test folder>

A true item counts as found if a box of the same class overlaps it with IoU >= 0.5.
Prints a table (found, recall, mean IoU, centre error in pixels, false positives)
and saves it as JSON next to the model.
"""

import argparse
import json
import os

import numpy as np
from PIL import Image

from shelf_pick_perception.detector import box_iou, load_model, predict


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', default=os.path.expanduser('~/shelf_pick_data/test'))
    ap.add_argument('--model', default=os.path.expanduser('~/shelf_pick_data/models/detector.pt'))
    ap.add_argument('--score', type=float, default=0.5)
    args = ap.parse_args()

    model, classes = load_model(args.model)
    with open(os.path.join(args.data, 'labels.json')) as f:
        samples = json.load(f)['samples']
    stats = {c: {'gt': 0, 'hit': 0, 'iou': [], 'centre_px': []} for c in classes[1:]}
    false_pos = 0
    for s in samples:
        img = np.array(Image.open(os.path.join(args.data, 'images', s['file'])).convert('RGB'))
        dets = predict(model, img, args.score)
        used = set()
        for box, name in zip(s['boxes'], s['labels']):
            st = stats[name]
            st['gt'] += 1
            cand = [(i, d) for i, d in enumerate(dets) if classes[d[0]] == name]
            if not cand:
                continue
            i, best = max(cand, key=lambda c: box_iou(c[1][2], box))
            iou = box_iou(best[2], box)
            if iou >= 0.5:
                st['hit'] += 1
                used.add(i)
                st['iou'].append(iou)
                cb = ((best[2][0] + best[2][2]) / 2, (best[2][1] + best[2][3]) / 2)
                ct = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                st['centre_px'].append(float(np.hypot(cb[0] - ct[0], cb[1] - ct[1])))
        false_pos += len([i for i in range(len(dets)) if i not in used])

    print(f'\nTest set: {len(samples)} held-out images, score threshold {args.score}\n')
    print('| item | instances | detected (IoU>=0.5) | recall | mean IoU | mean centre error (px) |')
    print('|---|---|---|---|---|---|')
    summary = {}
    for name, st in stats.items():
        rec = st['hit'] / st['gt'] if st['gt'] else 0.0
        miou = float(np.mean(st['iou'])) if st['iou'] else 0.0
        cerr = float(np.mean(st['centre_px'])) if st['centre_px'] else float('nan')
        summary[name] = {'instances': st['gt'], 'detected': st['hit'], 'recall': rec,
                         'mean_iou': miou, 'mean_centre_error_px': cerr}
        print(f'| {name} | {st["gt"]} | {st["hit"]} | {rec:.1%} | {miou:.2f} | {cerr:.1f} |')
    print(f'\nfalse positives (extra or wrong-class boxes): {false_pos}')
    summary['false_positives'] = false_pos
    stem = os.path.splitext(os.path.basename(args.model))[0]
    split = os.path.basename(os.path.normpath(args.data))
    name = 'eval.json' if (stem, split) == ('detector', 'test') else f'eval_{stem}_{split}.json'
    out = os.path.join(os.path.dirname(os.path.abspath(args.model)), name)
    with open(out, 'w') as f:
        json.dump(summary, f, indent=1)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
