"""Full-split COCO evaluation in each modality's native coordinate system."""

import json
from pathlib import Path

import torch

from rocodet.datasets.loader import make_loader, to_device

from .metrics import coco_metrics, ground_truth


@torch.no_grad()
def evaluate(model, dataset, batch_size, device, output=None):
    model.eval()
    predictions = {"rgb": [], "rdm": []}
    rows = []
    for images, targets, batch in make_loader(dataset, batch_size):
        images, _ = to_device(images, targets, device)
        current = model.predict(images, batch)
        for side, records in predictions.items():
            records.extend(current[side])
        rows.extend(batch)
    if [row["sample_id"] for row in rows] != [row["sample_id"] for row in dataset.rows]:
        raise RuntimeError("Evaluation did not preserve the complete split order")
    result = {"frames": len(rows), "sample_ids": [row["sample_id"] for row in rows], "metrics": {}}
    directory = Path(output) if output else None
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    for side, records in predictions.items():
        truth = ground_truth(rows, side)
        curve = directory / f"{side}_pr_curve.json" if directory else None
        result["metrics"][side] = coco_metrics(truth, records, curve)
        if directory:
            for name, value in (("predictions", records), ("ground_truth", truth)):
                (directory / f"{side}_{name}.json").write_text(
                    json.dumps(value, allow_nan=False), encoding="utf-8"
                )
    if directory:
        (directory / "metrics.json").write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
        )
    return result
