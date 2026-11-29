"""Raw-array training augmentation only. Annotation coordinates are unchanged."""

import copy
import hashlib
import json

import numpy as np

from rocodet.datasets.corruptions import corrupt_rdm, corrupt_rgb

VERSION = "paired-corruption-v1"


def apply_training_corruption(
    rgb, rdm, targets, *, dataset, sample_id, epoch, seed, split, train_std
):
    if split != "train":
        raise ValueError("This sampler is training-only")
    if type(epoch) != int or epoch < 0:
        raise ValueError("Invalid epoch")
    raw = json.dumps([VERSION, dataset, sample_id, epoch, seed], separators=(",", ":")).encode()
    draw_seed = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
    rng = np.random.default_rng(draw_seed)
    # Frozen prospective mixture; no TEST-derived condition selection.
    mode = rng.choice(3, p=[0.7, 0.15, 0.15])
    condition = {s: (0, 0) for s in ("rgb", "rdm")}
    for s in ("rgb",) if mode == 1 else ("rdm",) if mode == 2 else ():
        condition[s] = (int(rng.integers(1, 6)), int(rng.integers(1, 6)))
    arrays = {}
    for s, x, fn in [("rgb", rgb, corrupt_rgb), ("rdm", rdm, corrupt_rdm)]:
        k, l = condition[s]
        arrays[s] = fn(
            x,
            k,
            l,
            int(rng.integers(0, 2**63 - 1)),
            **({"train_std": train_std} if s == "rdm" else {}),
        )
    out = copy.deepcopy(targets)
    for s in ("rgb", "rdm"):
        k, l = condition[s]
        out[s].update(type=k, level=l, quality_label_source=VERSION)
    return (
        arrays,
        out,
        {
            "version": VERSION,
            "draw_seed": draw_seed,
            "condition": condition,
            "split": split,
            "labels_and_boxes_preserved": True,
        },
    )
