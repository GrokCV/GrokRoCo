"""Native paired-data schema and safe data-root-relative input resolution."""

import json
from pathlib import Path, PurePosixPath, PureWindowsPath

CLASSES = ["pedestrian", "cyclist", "carrada_car", "radial_vehicle", "flow_waste"]
ACTIVE = {"CARRADA": [0, 1, 2], "RADIal": [3], "FloW-RI": [4]}


def read_rows(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def resolve_input(data_root, relative):
    text = str(relative)
    windows = PureWindowsPath(text)
    posix = PurePosixPath(text.replace("\\", "/"))
    if windows.drive or windows.root or posix.is_absolute() or ".." in posix.parts:
        raise ValueError(f"Model input must be a relative path without traversal: {text}")
    if not text or text in (".", "./"):
        raise ValueError("Model input path must name a file")
    root = Path(data_root).resolve(strict=True)
    candidate = (root / Path(*posix.parts)).resolve(strict=True)
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise ValueError(f"Model input escapes data root or is not a file: {text}")
    return candidate


def read_rdm(row, data_root):
    import numpy as np

    path = resolve_input(data_root, row["rd_path"])
    if path.suffix.lower() == ".mat":
        from scipy.io import loadmat

        payload = loadmat(path, variable_names=["RDM1"])
        if "RDM1" not in payload:
            raise KeyError(f"Missing native RDM1: {path}")
        image = payload["RDM1"]
    elif path.suffix.lower() == ".npy":
        image = np.load(path, allow_pickle=False)
    else:
        raise ValueError(f"Unsupported RDM input extension: {path.suffix}")
    if image.ndim != 2 or np.iscomplexobj(image) or not np.isfinite(image).all():
        raise ValueError(f"Expected finite real single-channel native RDM: {path}, {image.shape}")
    if list(image.shape[::-1]) != row["rdm"]["native_size_wh"]:
        raise ValueError(f"RDM image/annotation coordinates disagree: {row['sample_id']}")
    image = image.astype(np.float32)
    if not np.isfinite(image).all():
        raise ValueError(f"RDM overflows model float32 dtype: {path}")
    return image


def validate_target(row, modality):
    import math

    target = row[modality]
    width, height = target["native_size_wh"]
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid native dimensions: {row['sample_id']} {modality}")
    if len(target["boxes_xyxy"]) != len(target["labels"]):
        raise ValueError(f"Box/label counts differ: {row['sample_id']} {modality}")
    for box, label in zip(target["boxes_xyxy"], target["labels"]):
        if len(box) != 4 or not all(math.isfinite(v) for v in box):
            raise ValueError(f"Nonfinite/malformed box: {row['sample_id']} {modality}")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"Box outside native grid: {row['sample_id']} {modality}: {box}")
        if label not in ACTIVE[row["dataset_id"]]:
            raise ValueError(
                f"Category outside native domain: {row['sample_id']} {modality}: {label}"
            )
