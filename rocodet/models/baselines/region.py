"""Torchvision Faster R-CNN and MMDetection adapters."""

from pathlib import Path

import torch
from torch import nn

from ..rtdetr import load_upstream
from .common import initialize, resize_and_pad

CONFIGS = {
    "cascade_rcnn": "cascade_rcnn/cascade-rcnn_r50_fpn_1x_coco.py",
    "fcos": "fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py",
    "deformable_detr": "deformable_detr/deformable-detr_r50_16xb2-50e_coco.py",
    "retinanet": "retinanet/retinanet_r18_fpn_1x_coco.py",
}


def r18_backbone(reference_root, checkpoint, deformable=False):
    backbone = load_upstream(reference_root).Backbone(
        18,
        variant="d",
        return_idx=[1, 2, 3] if deformable else [0, 1, 2, 3],
        freeze_at=-1,
        freeze_norm=False,
        pretrained=False,
    )
    if checkpoint:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload["ema"].get("module", payload["ema"])
        backbone.load_state_dict(
            {k.removeprefix("backbone."): v for k, v in state.items() if k.startswith("backbone.")},
            strict=True,
        )
    return backbone


class FeatureMaps(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.body = backbone

    def forward(self, x):
        return {str(i): value for i, value in enumerate(self.body(x))}


def faster_rcnn(classes, reference_root, checkpoint, backbone_checkpoint):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.ops import FeaturePyramidNetwork
    from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

    model = fasterrcnn_resnet50_fpn_v2(
        weights=None, weights_backbone=None, min_size=640, max_size=640, box_detections_per_img=50
    )
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    dim = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(dim, classes + 1)
    model.backbone.body = FeatureMaps(r18_backbone(reference_root, backbone_checkpoint))
    old = model.backbone.fpn.state_dict()
    fpn = FeaturePyramidNetwork([64, 128, 256, 512], 256, extra_blocks=LastLevelMaxPool())
    dest = fpn.state_dict()
    fpn.load_state_dict(
        {k: v for k, v in old.items() if k in dest and dest[k].shape == v.shape}, strict=False
    )
    model.backbone.fpn = fpn
    return model


def build(name, classes, reference_root, checkpoint, backbone_checkpoint):
    if name != "retinanet" and checkpoint and not backbone_checkpoint:
        raise ValueError("The adapted R18 backbone requires --backbone-checkpoint for training")
    if name == "faster_rcnn":
        return faster_rcnn(classes, reference_root, checkpoint, backbone_checkpoint)

    import mmdet
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules
    from mmengine.config import Config
    from mmengine.logging import MMLogger

    register_all_modules(init_default_scope=True)
    package = Path(mmdet.__file__).resolve().parent
    configs = package / ".mim/configs"
    if not configs.is_dir():
        configs = package.parent / "configs"
    cfg = Config.fromfile(str(configs / CONFIGS[name])).model
    cfg.backbone.init_cfg = None
    if name != "retinanet":
        cfg.backbone.update(depth=18, frozen_stages=-1, style="pytorch", norm_eval=True)
        cfg.neck.in_channels = [128, 256, 512] if name == "deformable_detr" else [64, 128, 256, 512]
    if name == "cascade_rcnn":
        for head in cfg.roi_head.bbox_head:
            head.num_classes = classes
        cfg.test_cfg.rcnn.max_per_img = 50
    else:
        cfg.bbox_head.num_classes = classes
        cfg.test_cfg.max_per_img = 50
    if name == "deformable_detr":
        cfg.num_queries = 50
    cfg.data_preprocessor = {
        "type": "DetDataPreprocessor",
        "mean": [0.0] * 3,
        "std": [1.0] * 3,
        "bgr_to_rgb": False,
        "pad_size_divisor": 32,
    }
    model = MODELS.build(cfg)
    logger = MMLogger.get_current_instance()
    previous_level = logger.level
    try:
        logger.setLevel("WARNING")
        model.init_weights()
    finally:
        logger.setLevel(previous_level)
    if checkpoint:
        initialize(model, checkpoint, skip_backbone=name != "retinanet")
    if name != "retinanet":
        model.backbone = r18_backbone(
            reference_root, backbone_checkpoint, name == "deformable_detr"
        )
    return model


def prepare(images, side, name):
    if name == "faster_rcnn":
        return (images if side == "rgb" else images.repeat(1, 3, 1, 1)), images.shape[-2:]
    if side == "rgb":
        mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        images = (images - mean) / std
    return resize_and_pad(images, side)


def boxes_xyxy(target, shape):
    h, w = shape
    boxes = target["boxes"] * target["boxes"].new_tensor([w, h, w, h])
    return torch.cat((boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2), dim=1)


def samples(images, shape, targets=None, rows=None):
    from mmdet.structures import DetDataSample
    from mmengine.structures import InstanceData

    batch = []
    for i in range(len(images)):
        sample = DetDataSample(
            metainfo={
                "img_shape": shape,
                "ori_shape": shape,
                "pad_shape": tuple(images.shape[-2:]),
                "batch_input_shape": tuple(images.shape[-2:]),
                "scale_factor": (1.0, 1.0),
                "img_id": rows[i]["image_id"] if rows else i,
            }
        )
        if targets is not None:
            sample.gt_instances = InstanceData(
                bboxes=boxes_xyxy(targets[i], shape), labels=targets[i]["labels"]
            )
        batch.append(sample)
    return batch


def loss(branch, name, images, shape, targets):
    if name == "faster_rcnn":
        annotations = [{"boxes": boxes_xyxy(t, shape), "labels": t["labels"] + 1} for t in targets]
        return sum(branch(list(images), annotations).values())
    values = branch.loss(images, samples(images, shape, targets=targets))
    return sum(
        (sum(value) if isinstance(value, list) else value).mean()
        for key, value in values.items()
        if "loss" in key
    )


def predict(branch, name, images, shape, rows):
    if name == "faster_rcnn":
        return [(p["boxes"], p["scores"], p["labels"] - 1) for p in branch(list(images))]
    results = branch.predict(images, samples(images, shape, rows=rows), rescale=False)
    return [
        (p.pred_instances.bboxes, p.pred_instances.scores, p.pred_instances.labels) for p in results
    ]
