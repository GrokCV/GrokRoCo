"""Atomic checkpoint writes and strict model loading."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_weights(model, path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    recorded = payload.get("config")
    if recorded:
        fields = ["model", "dataset", "ablation"]
        if model.config["model"] in ("rocodet", "rtdetrv2"):
            fields.extend(["class_indices", "num_queries", "num_classes", "position_area"])
        if any(recorded.get(key) != model.config.get(key) for key in fields):
            raise ValueError("Checkpoint and model configurations disagree")
    model.load_state_dict(payload["model"], strict=True)
    return payload


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
