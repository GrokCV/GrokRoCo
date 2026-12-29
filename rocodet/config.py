"""Dataset configurations shared by the paired detectors."""

import json
import secrets
from pathlib import Path

from .variants import ABLATIONS, BASELINES


def training_seed(config, checkpoint_seed=None):
    seed = config.get("seed")
    if checkpoint_seed is not None:
        if seed is not None and seed != checkpoint_seed:
            raise ValueError("Resume seed differs from the checkpoint")
        seed = checkpoint_seed
    if seed is None:
        seed = secrets.randbits(32)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer in [0, 2**32)")
    return seed


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config["model"] not in ("rocodet", *BASELINES):
        raise ValueError("Unknown detector")
    if "ablation" in config and (
        config["model"] != "rocodet" or config["ablation"] not in ABLATIONS
    ):
        raise ValueError("Invalid RoCoDet ablation")
    if config["batch_size"] < 1 or config["epochs"] < 1:
        raise ValueError("Batch size and epochs must be positive")
    if config["model"] == "rocodet" and config.get("position_area") is None:
        raise ValueError("RoCoDet requires train-fitted position–area bins")
    return config


def reference_root(value=None):
    import os

    return Path(
        value
        or os.environ.get("ROCODET_REFERENCE_ROOT")
        or Path(__file__).resolve().parents[1] / "third_party/RT-DETR/rtdetrv2_pytorch"
    )
