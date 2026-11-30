"""Run the paper's single-input corruption or spatial-shift evaluation grid."""

import hashlib
import json
from functools import partial
from statistics import mean

from rocodet.datasets.corruptions import RDM_TYPES, RGB_TYPES, corrupt_rdm, corrupt_rgb
from rocodet.datasets.spatial import SPATIAL_TYPES, shift_rgb

from .evaluator import evaluate


def corruption_seed(row, side, kind):
    key = ["single-side-5types-5levels-v1", row["dataset_id"], row["sample_id"], side, kind]
    payload = json.dumps(key, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def apply_condition(rgb, rdm, row, stats, protocol, side, kind, level, retention=None):
    if protocol == "spatial":
        rgb, row = shift_rgb(rgb, row, kind, level)
        if retention is not None:
            for key, value in row["spatial_retention"].items():
                retention[key] += value
    else:
        seed = corruption_seed(row, side, kind)
        if side == "rgb":
            rgb = corrupt_rgb(rgb, kind, level, seed)
        else:
            rdm = corrupt_rdm(rdm, kind, level, seed, train_std=stats["std"])
    return rgb, rdm, row


def conditions(protocol, level=None):
    groups = (
        (("rgb", SPATIAL_TYPES),)
        if protocol == "spatial"
        else (("rgb", RGB_TYPES), ("rdm", RDM_TYPES))
    )
    for side, names in groups:
        for kind, name in enumerate(names, 1):
            for severity in [level] if level is not None else range(1, 6):
                yield side, kind, name, severity


def ap50_percent(result):
    scores = {side: result["metrics"][side]["AP50"] for side in ("rgb", "rdm")}
    if any(score is None for score in scores.values()):
        raise ValueError("AP50 is undefined for this split or condition")
    scores = {side: 100 * score for side, score in scores.items()}
    return {**scores, "avg": mean(scores.values())}


def evaluate_robustness(model, dataset_for, batch_size, device, output, protocol, level=None):
    output.mkdir(parents=True, exist_ok=True)
    clean_result = evaluate(model, dataset_for(), batch_size, device, output / "clean")
    clean = ap50_percent(clean_result)
    records = []
    for side, kind, name, severity in conditions(protocol, level):
        retention = {"original_targets": 0, "below30": 0, "fully_out": 0}

        transform = partial(
            apply_condition,
            protocol=protocol,
            side=side,
            kind=kind,
            level=severity,
            retention=retention,
        )
        result = evaluate(model, dataset_for(transform), batch_size, device)
        if result["sample_ids"] != clean_result["sample_ids"]:
            raise RuntimeError("Perturbed data must use the same ordered split as clean data")
        scores = ap50_percent(result)
        record = {
            "side": side,
            "type": name,
            "kind": kind,
            "level": severity,
            "frames": result["frames"],
            "AP50_percent": scores,
            "drop_pp": {key: clean[key] - scores[key] for key in clean},
        }
        if protocol == "spatial":
            record["target_retention"] = retention
        records.append(record)
        print(f"{side} {name} L{severity}: Avg AP50 {scores['avg']:.2f}%", flush=True)

    summary = {
        "protocol": protocol,
        "severity_filter": level,
        "frames_per_condition": clean_result["frames"],
        "clean_AP50_percent": clean,
        "conditions": records,
        "mean_AP50_percent": {
            key: mean(record["AP50_percent"][key] for record in records) for key in clean
        },
    }
    path = output / "robustness.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(records)} conditions to {path}")
