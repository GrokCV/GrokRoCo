"""Two independent YOLO branches using the detector's native loss and decoding."""

from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from torch import nn

from .common import initialize, resize_and_pad


def build(name, classes, checkpoint):
    if name == "yolox_s":
        from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead

        branch = YOLOX(YOLOPAFPN(0.33, 0.5), YOLOXHead(classes, 0.5))
        for module in branch.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps, module.momentum = 1e-3, 0.03
        branch.head.initialize_biases(0.01)
    elif name in ("yolov5s", "yolov9_s"):
        from models import yolo

        root = Path(yolo.__file__).resolve().parents[1]
        v5 = name == "yolov5s"
        config = "models/yolov5s.yaml" if v5 else "models/detect/yolov9-s.yaml"
        if not (root / config).is_file():
            raise ImportError(f"Set PYTHONPATH to the {name} checkout before running this command")
        branch = yolo.Model(str(root / config), ch=3, nc=classes)
        hyp = "hyp.scratch-low.yaml" if v5 else "hyp.scratch-high.yaml"
        branch.hyp = yaml.safe_load((root / "data/hyps" / hyp).read_text(encoding="utf-8"))
        branch.hyp["label_smoothing"] = 0.0
        if v5:
            gain = 3 / branch.model[-1].nl
            branch.hyp["box"] *= gain
            branch.hyp["cls"] *= classes / 80 * gain
            branch.hyp["obj"] *= gain
            branch.nc = classes
    else:
        if name == "yolov10_s":
            from ultralytics.nn.tasks import YOLOv10DetectionModel

            branch = YOLOv10DetectionModel("yolov10s.yaml", ch=3, nc=classes, verbose=False)
        else:
            from ultralytics.nn.tasks import DetectionModel

            branch = DetectionModel("yolov8s.yaml", ch=3, nc=classes, verbose=False)
        branch.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    if checkpoint:
        initialize(branch, checkpoint)
    return branch


def prepare(images, side, name):
    x, shape = resize_and_pad(images, side)
    if side == "rgb" and name == "yolox_s":
        x = x[:, [2, 1, 0]] * 255
    return x, shape


def loss(branch, name, images, shape, targets):
    h, w = shape
    if name == "yolox_s":
        count = max(1, max(len(t["labels"]) for t in targets))
        packed = images.new_zeros(len(images), count, 5)
        for i, target in enumerate(targets):
            n = len(target["labels"])
            packed[i, :n, 0] = target["labels"]
            packed[i, :n, 1:] = target["boxes"] * images.new_tensor([w, h, w, h])
        return branch(images, packed)["total_loss"]

    indices, labels, boxes = [], [], []
    for i, target in enumerate(targets):
        indices.append(images.new_full((len(target["labels"]),), i))
        labels.append(target["labels"][:, None])
        factor = images.new_tensor([w / images.shape[-1], h / images.shape[-2]]).repeat(2)
        boxes.append(target["boxes"] * factor)
    indices, labels, boxes = map(torch.cat, (indices, labels, boxes))
    if name in ("yolov5s", "yolov9_s"):
        if name == "yolov5s":
            from utils.loss import ComputeLoss
        else:
            from utils.loss_tal_dual import ComputeLoss
        packed = torch.cat((indices[:, None], labels, boxes), dim=1)
        total, _ = ComputeLoss(branch)(branch(images), packed)
    else:
        total, _ = branch({"img": images, "batch_idx": indices, "cls": labels, "bboxes": boxes})
    return total.sum() / len(images)


def predict(branch, name, images, shape, rows):
    raw = branch(images)
    if name == "yolox_s":
        from yolox.utils.boxes import postprocess

        detections = postprocess(raw, branch.head.num_classes, 0.001, 0.65, class_agnostic=False)
        results = []
        for detection in detections:
            if detection is None:
                detection = images.new_empty((0, 7))
            scores = detection[:, 4] * detection[:, 5]
            keep = scores.argsort(descending=True)[:50]
            results.append((detection[keep, :4], scores[keep], detection[keep, 6]))
        return results
    if name == "yolov10_s":
        from ultralytics.utils.ops import v10postprocess, xywh2xyxy

        proposals = raw["one2one"]
        if isinstance(proposals, tuple):
            proposals = proposals[0]
        boxes, scores, labels = v10postprocess(proposals.permute(0, 2, 1), 50, branch.model[-1].nc)
        return zip(xywh2xyxy(boxes), scores, labels, strict=True)
    if name == "yolov8s":
        from ultralytics.utils.ops import non_max_suppression

        detections = non_max_suppression(
            raw, conf_thres=0.001, iou_thres=0.7, max_det=50, max_time_img=1e6
        )
    else:
        from utils.general import non_max_suppression

        # YOLOv9 uses the second head. Process images independently to avoid
        # the upstream NMS time limit silently skipping the tail of a batch.
        output = raw[0] if name == "yolov5s" else raw[0][1]
        detections = [non_max_suppression(x, 0.001, 0.7, max_det=50)[0] for x in output.split(1)]
    return [(d[:, :4], d[:, 4], d[:, 5]) for d in detections]
