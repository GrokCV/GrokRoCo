"""Deterministic RGB horizontal flipping with synchronized native boxes."""

import copy
import hashlib
import json

import numpy as np


def apply_pair(rgb, rdm, row, *, seed, epoch, split):
    if split != "train" or row["split"] != "train":
        raise ValueError("Flipping is only applied to training frames")
    key = json.dumps(
        ["rgb-horizontal-flip-v1", seed, epoch, row["dataset_id"], row["sample_id"], "rgb"],
        separators=(",", ":"),
    ).encode()
    flipped = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") < 2**63
    result = copy.deepcopy(row)
    image = rgb.copy()
    if flipped:
        image = np.ascontiguousarray(image[:, ::-1])
        boxes = np.asarray(result["rgb"]["boxes_xyxy"], dtype=np.float64).reshape(-1, 4)
        boxes[:, [0, 2]] = image.shape[1] - boxes[:, [2, 0]]
        result["rgb"]["boxes_xyxy"] = boxes.tolist()
    return {"rgb": image, "rdm": rdm.copy()}, result, {"rgb_flipped": flipped}
