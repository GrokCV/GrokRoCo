"""Independent native detectors with the same public API as RoCoDet."""

import copy

import torch
from torch import nn

from . import region, yolo

SIDES = ("rgb", "rdm")


class IndependentDetector(nn.Module):
    def __init__(self, config, reference_root, coco_checkpoint=None, backbone_checkpoint=None):
        super().__init__()
        self.config = copy.deepcopy(config)
        self.name = config["model"]
        classes = len(config["class_indices"])
        if self.name.startswith("yolo"):
            branch = yolo.build(self.name, classes, coco_checkpoint)
        else:
            branch = region.build(
                self.name, classes, reference_root, coco_checkpoint, backbone_checkpoint
            )
        self.rgb = branch
        self.rdm = copy.deepcopy(branch)
        if self.name == "faster_rcnn":
            self.rdm.transform.image_mean = [0.0] * 3
            self.rdm.transform.image_std = [1.0] * 3

    @property
    def adapter(self):
        return yolo if self.name.startswith("yolo") else region

    def losses(self, images, targets):
        parts = {}
        for side in SIDES:
            if not all(t["valid"] for t in targets[side]):
                raise ValueError("Independent detectors require fully annotated frames")
            tensor, shape = self.adapter.prepare(images[side], side, self.name)
            loss = self.adapter.loss(getattr(self, side), self.name, tensor, shape, targets[side])
            parts[side + "/detection"] = loss * 0.5
        return parts

    @torch.no_grad()
    def predict(self, images, rows):
        predictions = {}
        for side in SIDES:
            tensor, shape = self.adapter.prepare(images[side], side, self.name)
            results = self.adapter.predict(getattr(self, side), self.name, tensor, shape, rows)
            records = []
            height, width = shape
            for row, (boxes, scores, labels) in zip(rows, results, strict=True):
                native_w, native_h = row[side]["native_size_wh"]
                boxes = boxes.float().cpu().clone()
                boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width) * (native_w / width)
                boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height) * (native_h / height)
                for box, score, label in zip(
                    boxes.tolist(), scores.tolist(), labels.tolist(), strict=True
                ):
                    x, y, x2, y2 = box
                    if x2 > x and y2 > y:
                        records.append(
                            {
                                "image_id": row["image_id"],
                                "category_id": int(label) + 1,
                                "score": float(score),
                                "bbox": [x, y, x2 - x, y2 - y],
                            }
                        )
            predictions[side] = records
        return predictions
