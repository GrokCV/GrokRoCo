"""Integration with the separately downloaded official RT-DETRv2 implementation."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


def load_upstream(reference_root):
    root = Path(reference_root).resolve()
    if not (root / "src/zoo/rtdetr/rtdetrv2_decoder.py").is_file():
        raise FileNotFoundError(f"Expected rtdetrv2_pytorch/src under {root}")
    sys.path.insert(0, str(root))
    names = {
        "Backbone": ("src.nn.backbone.presnet", "PResNet"),
        "Encoder": ("src.zoo.rtdetr.hybrid_encoder", "HybridEncoder"),
        "Decoder": ("src.zoo.rtdetr.rtdetrv2_decoder", "RTDETRTransformerv2"),
        "Matcher": ("src.zoo.rtdetr.matcher", "HungarianMatcher"),
        "Criterion": ("src.zoo.rtdetr.rtdetrv2_criterion", "RTDETRCriterionv2"),
    }
    coco_modules = {
        name: importlib.import_module(name)
        for name in ("pycocotools", "pycocotools.coco", "pycocotools.cocoeval", "pycocotools.mask")
    }
    modules = {}
    try:
        for name, (module_name, attribute) in names.items():
            module = importlib.import_module(module_name)
            if not Path(module.__file__).resolve().is_relative_to(root):
                raise RuntimeError(
                    f"Another RT-DETR source tree is already imported: {module.__file__}"
                )
            modules[name] = getattr(module, attribute)
    finally:
        # Upstream imports replace these modules with faster-coco-eval globally.
        # Keep the standard evaluator's per-image matches for threshold counts.
        sys.modules.update(coco_modules)
    return SimpleNamespace(**modules)


class DetectionBranch(nn.Module):
    def __init__(self, upstream, config):
        super().__init__()
        self.backbone = upstream.Backbone(
            18, variant="d", return_idx=[1, 2, 3], freeze_at=-1, freeze_norm=False, pretrained=False
        )
        self.encoder = upstream.Encoder(
            in_channels=[128, 256, 512],
            feat_strides=[8, 16, 32],
            hidden_dim=256,
            expansion=0.5,
            eval_spatial_size=None,
        )
        self.decoder = upstream.Decoder(
            num_classes=config["num_classes"],
            hidden_dim=256,
            num_queries=config["num_queries"],
            feat_channels=[256] * 3,
            feat_strides=[8, 16, 32],
            num_levels=3,
            num_points=[4] * 3,
            nhead=8,
            num_layers=3,
            dim_feedforward=1024,
            dropout=0.0,
            num_denoising=100,
            eval_spatial_size=None,
            aux_loss=True,
        )


def initialize_coco(branch, checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "ema" in payload:
        state = payload["ema"].get("module", payload["ema"])
    else:
        state = payload.get("model", payload.get("state_dict", payload))
    destination = branch.state_dict()
    compatible = {
        key.removeprefix("module."): value
        for key, value in state.items()
        if key.removeprefix("module.") in destination
        and destination[key.removeprefix("module.")].shape == value.shape
    }
    if "backbone.conv1.conv1_1.conv.weight" not in compatible or not any(
        key.startswith("decoder.") for key in compatible
    ):
        raise ValueError(
            "The initialization checkpoint must contain a compatible RT-DETRv2-R18 backbone and decoder"
        )
    branch.load_state_dict(compatible, strict=False)
    return {
        "loaded_tensors": len(compatible),
        "new_tensors": sorted(set(destination) - set(compatible)),
    }


def build_criterion(upstream, classes):
    matcher = upstream.Matcher(
        {"cost_class": 2.0, "cost_bbox": 5.0, "cost_giou": 2.0},
        use_focal_loss=True,
        alpha=0.25,
        gamma=2.0,
    )
    return upstream.Criterion(
        matcher,
        {"loss_vfl": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0},
        ["vfl", "boxes"],
        alpha=0.75,
        gamma=2.0,
        num_classes=classes,
    )
