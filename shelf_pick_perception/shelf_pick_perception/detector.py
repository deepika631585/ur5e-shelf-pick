"""The item detector model (PyTorch + torchvision), used by training,
evaluation and the ROS node.

Model: torchvision Faster R-CNN with a MobileNetV3-Large backbone at 320 px
(fasterrcnn_mobilenet_v3_large_320_fpn), starting from torchvision's COCO
weights and fine-tuned on our Gazebo images. Small enough to train on a CPU.
The saved .pt file contains the weights and the class names.
"""

import json
import os

import numpy as np


def build_model(num_classes, pretrained=True):
    """num_classes includes the background class (items + 1)."""
    import torchvision
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    if pretrained:
        model = fasterrcnn_mobilenet_v3_large_320_fpn(weights='DEFAULT')
    else:   # no downloads at all (loading a trained model, or offline tests)
        model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    del torchvision
    return model


def save_model(model, classes, path):
    import torch
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'classes': list(classes)}, path)
    with open(os.path.splitext(path)[0] + '_classes.json', 'w') as f:
        json.dump(list(classes), f)


def load_model(path):
    """-> (model in eval mode, list of class names; index 0 = background)."""
    import torch
    ckpt = torch.load(path, map_location='cpu')
    classes = ckpt['classes']
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, classes


def predict(model, image_rgb: np.ndarray, score_threshold=0.5):
    """image_rgb: HxWx3 uint8. -> list of (label_index, score, [x1, y1, x2, y2])."""
    import torch
    t = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
    with torch.no_grad():
        out = model([t])[0]
    dets = []
    for box, label, score in zip(out['boxes'], out['labels'], out['scores']):
        if float(score) >= score_threshold:
            dets.append((int(label), float(score), [float(v) for v in box]))
    return dets


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
