"""Native-domain paired data and homogeneous-domain batches for paired RGB and RDM detection."""

import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from rocodet.datasets.augmentation import apply_training_corruption
from rocodet.datasets.flip import apply_pair
from rocodet.datasets.schema import (
    ACTIVE,
    read_rdm,
    resolve_input,
    validate_target,
)


def partial_classification(row, modality):
    return bool(row[modality].get("partial_classification", False))


class PairedDataset(Dataset):
    def __init__(
        self, rows, stats, train=False, seed=42, data_root=None, evaluation_transform=None
    ):
        if train and evaluation_transform is not None:
            raise ValueError("Evaluation transforms require a non-training split")
        self.evaluation_transform = evaluation_transform
        if data_root is None:
            raise ValueError("An explicit dataset data_root is required")
        self.data_root = Path(data_root).resolve(strict=True)
        self.rows, self.stats, self.train, self.seed = rows, stats, train, seed
        for row in rows:
            for modality in ("rgb", "rdm"):
                validate_target(row, modality)
            normalizer = stats[row["dataset_id"]]
            if (
                not np.isfinite(normalizer["mean"])
                or not np.isfinite(normalizer["std"])
                or normalizer["std"] <= 0
            ):
                raise ValueError("RDM mean/std must be finite with positive std")
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        active = ACTIVE[row["dataset_id"]]
        with Image.open(resolve_input(self.data_root, row["camera_path"])) as source:
            rgb = np.array(source.convert("RGB"))
        if list(rgb.shape[1::-1]) != row["rgb"]["native_size_wh"]:
            raise ValueError(f"RGB image/annotation coordinates disagree: {row['sample_id']}")
        rdm = read_rdm(row, self.data_root)
        if self.evaluation_transform is not None:
            rgb, rdm, row = self.evaluation_transform(rgb, rdm, row, self.stats[row["dataset_id"]])
        if self.train:
            arrays, row, flip_receipt = apply_pair(
                rgb, rdm, row, seed=self.seed, epoch=self.epoch, split="train"
            )
            rgb, rdm = arrays["rgb"], arrays["rdm"]
            row = dict(row, quality_flip=flip_receipt)
        targets = {}
        for modality in ("rgb", "rdm"):
            item = row[modality]
            boxes = np.array(item["boxes_xyxy"], dtype=np.float32).reshape(-1, 4)
            width, height = item["native_size_wh"]
            boxes[:, 2:] -= boxes[:, :2]
            if np.any(boxes[:, 2:] <= 0):
                raise ValueError(f"Nonpositive native box: {row['sample_id']} {modality}")
            boxes[:, :2] += boxes[:, 2:] * 0.5
            boxes /= np.array([width, height, width, height], dtype=np.float32)
            targets[modality] = {
                "boxes": torch.from_numpy(boxes),
                "labels": torch.tensor(
                    [active.index(label) for label in item["labels"]], dtype=torch.long
                ),
                "valid": item["supervision"] != "ignore",
                "partial_classification": partial_classification(row, modality),
                "type": 0,
                "level": 0,
            }
        if self.train:
            arrays, targets, receipt = apply_training_corruption(
                rgb,
                rdm,
                targets,
                dataset=row["dataset_id"],
                sample_id=row["sample_id"],
                epoch=self.epoch,
                seed=self.seed,
                split="train",
                train_std=self.stats[row["dataset_id"]]["std"],
            )
            rgb, rdm = arrays["rgb"], arrays["rdm"]
            row = dict(row, quality_corruption=receipt)
        else:
            for side in ("rgb", "rdm"):
                targets[side].update(
                    type=0, level=0, quality_label_source="declared_synthetic_corruption_v1"
                )
        rgb = np.array(Image.fromarray(rgb).resize((640, 640), Image.Resampling.BILINEAR))
        stats = self.stats[row["dataset_id"]]
        rdm = (rdm - stats["mean"]) / stats["std"]
        return (
            {
                "rgb": torch.from_numpy(rgb).permute(2, 0, 1).float() / 255,
                "rdm": torch.from_numpy(np.ascontiguousarray(rdm))[None],
            },
            targets,
            row,
        )


class DomainBatches(Sampler):
    """Ordinary no-replacement permutations with an unpadded final short batch."""

    def __init__(self, rows, batch, seed, epoch, train):
        self.groups = {}
        for index, row in enumerate(rows):
            self.groups.setdefault(row["dataset_id"], []).append(index)
        self.rows, self.batch, self.seed, self.epoch, self.train = rows, batch, seed, epoch, train

    def __len__(self):
        return sum(math.ceil(len(indices) / self.batch) for indices in self.groups.values())

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1009)
        batches = []
        for domain in sorted(self.groups):
            indices = self.groups[domain].copy()
            if self.train:
                rng.shuffle(indices)
            for start in range(0, len(indices), self.batch):
                chunk = indices[start : start + self.batch]
                batches.append(chunk)
        yield from batches


def collate(items):
    images, targets, rows = zip(*items)
    if len({row["dataset_id"] for row in rows}) != 1:
        raise ValueError("Batches must have exactly one dataset domain")
    return (
        {m: torch.stack([image[m] for image in images]) for m in ("rgb", "rdm")},
        {m: [target[m] for target in targets] for m in ("rgb", "rdm")},
        list(rows),
    )
