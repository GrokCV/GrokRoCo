"""Native paired image loading with deterministic per-epoch shuffling."""

import json
from pathlib import Path

from torch.utils.data import DataLoader

from .paired import DomainBatches, PairedDataset, collate


def make_dataset(root, dataset, split, seed=0, labels=None, evaluation_transform=None):
    label_root = Path(labels) if labels else Path(root) / "labels" / dataset
    filename = "val.jsonl" if split == "validation" else split + ".jsonl"
    rows = [
        json.loads(line)
        for line in (label_root / filename).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows or any(row["dataset_id"] != dataset for row in rows):
        raise ValueError("The split must contain frames from the configured dataset")
    stats = json.loads((label_root / "statistics.json").read_text(encoding="utf-8"))
    return PairedDataset(
        rows,
        stats,
        train=split == "train",
        seed=seed,
        data_root=root,
        evaluation_transform=evaluation_transform,
    )


def make_loader(dataset, batch_size, epoch=0):
    dataset.epoch = epoch
    sampler = DomainBatches(dataset.rows, batch_size, dataset.seed, epoch, dataset.train)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate, num_workers=0)


def to_device(images, targets, device):
    images = {side: value.to(device) for side, value in images.items()}
    targets = {
        side: [
            {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in target.items()
            }
            for target in items
        ]
        for side, items in targets.items()
    }
    return images, targets
