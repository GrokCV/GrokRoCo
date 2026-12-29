"""Paired native-coordinate detection with optional RoCoDet cooperation."""

import copy
from contextlib import contextmanager

import torch
from torch import nn

from .decoder import NativeDecode
from .interaction.cooperation import ReliabilityGuidedCooperation
from .rtdetr import DetectionBranch, build_criterion, initialize_coco, load_upstream


class PairedDetector(nn.Module):
    def __init__(self, config, reference_root, coco_checkpoint=None):
        super().__init__()
        if config["model"] not in ("rocodet", "rtdetrv2"):
            raise ValueError("model must be rocodet or rtdetrv2")
        self.config = copy.deepcopy(config)
        self.class_indices = config["class_indices"]
        self.num_queries = config["num_queries"]
        upstream = load_upstream(reference_root)
        rgb = DetectionBranch(upstream, config)
        if coco_checkpoint is not None:
            initialize_coco(rgb, coco_checkpoint)
        self.branches = nn.ModuleDict({"rgb": rgb, "rdm": copy.deepcopy(rgb)})
        self.cooperation = (
            ReliabilityGuidedCooperation(len(self.class_indices), config)
            if config["model"] == "rocodet"
            else None
        )
        self.criterion = build_criterion(upstream, len(self.class_indices))

    @contextmanager
    def compact_classes(self):
        handles, decoders = [], []
        for branch in self.branches.values():
            decoder = branch.decoder
            decoders.append((decoder, decoder.num_classes))
            decoder.num_classes = len(self.class_indices)

            def select(module, inputs, output):
                return output[..., self.class_indices]

            def select_denoising(module, inputs):
                indices = inputs[0]
                mapping = indices.new_tensor(self.class_indices + [self.config["num_classes"]])
                return (mapping[indices],)

            for head in [decoder.enc_score_head, *decoder.dec_score_head]:
                handles.append(head.register_forward_hook(select))
            handles.append(
                decoder.denoising_class_embed.register_forward_pre_hook(select_denoising)
            )
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
            for decoder, classes in decoders:
                decoder.num_classes = classes

    def forward(self, images, targets=None):
        if set(images) != {"rgb", "rdm"}:
            raise ValueError("A paired RGB/RDM batch is required")
        if images["rgb"].shape[1] != 3 or images["rdm"].shape[1] != 1:
            raise ValueError("Expected three-channel RGB and single-channel native RDM")
        if self.training and targets is None:
            raise ValueError("Training requires native labels for both modalities")
        features, states = {}, {}
        with torch.autocast(images["rgb"].device.type, enabled=False), self.compact_classes():
            for side, branch in self.branches.items():
                image = images[side].float()
                if side == "rdm":
                    image = image.repeat(1, 3, 1, 1)
                features[side] = branch.encoder(branch.backbone(image))
                native_targets = (
                    None
                    if targets is None
                    else [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets[side]]
                )
                states[side] = NativeDecode(branch.decoder, features[side], native_targets)
            queries = {side: state.tokens for side, state in states.items()}
            auxiliary = {}
            if self.cooperation is not None:
                queries, auxiliary = self.cooperation(
                    queries,
                    {side: state.scores for side, state in states.items()},
                    features,
                    targets,
                )
            outputs = {side: state.finish(queries[side]) for side, state in states.items()}
        return outputs, auxiliary

    def losses(self, images, targets):
        outputs, auxiliary = self(images, targets)
        losses = dict(auxiliary)
        for side in ("rgb", "rdm"):
            if not all(t.get("valid", True) for t in targets[side]):
                raise ValueError("This release trains on fully annotated paired frames")
            native = [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets[side]]
            for name, value in self.criterion(outputs[side], native).items():
                losses[side + "/" + name] = 0.5 * value
        return losses

    @torch.no_grad()
    def predict(self, images, rows):
        outputs, _ = self(images)
        predictions = {}
        for side, output in outputs.items():
            probability = output["pred_logits"].sigmoid()
            classes = probability.shape[-1]
            scores, indices = probability.flatten(1).topk(self.num_queries, dim=1)
            boxes = output["pred_boxes"].gather(
                1, (indices // classes)[..., None].expand(-1, -1, 4)
            )
            labels = indices % classes
            records = []
            for row, box, score, label in zip(rows, boxes, scores, labels):
                width, height = row[side]["native_size_wh"]
                xyxy = torch.cat(
                    [box[:, :2] - box[:, 2:] / 2, box[:, :2] + box[:, 2:] / 2], -1
                ).clamp(0, 1)
                xyxy *= box.new_tensor([width, height, width, height])
                for coordinates, confidence, category in zip(
                    xyxy.cpu().tolist(), score.cpu().tolist(), label.cpu().tolist()
                ):
                    x1, y1, x2, y2 = coordinates
                    if x2 > x1 and y2 > y1:
                        records.append(
                            {
                                "image_id": row["image_id"],
                                "category_id": category + 1,
                                "bbox": [x1, y1, x2 - x1, y2 - y1],
                                "score": confidence,
                            }
                        )
            predictions[side] = records
        return predictions


def build_detector(config, reference_root, coco_checkpoint=None, backbone_checkpoint=None):
    if config["model"] in ("rocodet", "rtdetrv2"):
        return PairedDetector(config, reference_root, coco_checkpoint)
    from .baselines import IndependentDetector

    return IndependentDetector(config, reference_root, coco_checkpoint, backbone_checkpoint)
