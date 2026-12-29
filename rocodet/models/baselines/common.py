"""Geometry and weight initialization shared by independent detectors."""

import torch
from torch.nn import functional as F


def resize_and_pad(images, side):
    if side == "rdm":
        height, width = images.shape[-2:]
        scale = 640 / max(height, width)
        size = (round(height * scale), round(width * scale))
        images = F.interpolate(
            images.repeat(1, 3, 1, 1), size, mode="bilinear", align_corners=False
        )
    h, w = images.shape[-2:]
    return F.pad(images, (0, (-w) % 32, 0, (-h) % 32)), (h, w)


def initialize(branch, checkpoint, *, skip_backbone=False):
    # Official YOLO archives may contain a serialized native model.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source = payload.get("state_dict", payload.get("model", payload))
    if hasattr(source, "state_dict"):
        source = source.float().state_dict()
    target = branch.state_dict()
    compatible = {}
    for key, tensor in source.items():
        if key not in target or (skip_backbone and key.startswith("backbone.")):
            continue
        if key.endswith("query_embedding.weight") and tensor.shape[0] >= target[key].shape[0]:
            tensor = tensor[: target[key].shape[0]]
        if target[key].shape == tensor.shape:
            compatible[key] = tensor
    if not compatible:
        raise ValueError("No matching parameters in the COCO initialization file")
    branch.load_state_dict(compatible, strict=False)
