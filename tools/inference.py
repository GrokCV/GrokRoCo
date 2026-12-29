"""Run one paired benchmark sample and save native-coordinate detections."""

import argparse
import json
from pathlib import Path

import torch

from rocodet.checkpoint import load_weights
from rocodet.config import load_config, reference_root
from rocodet.datasets.loader import make_dataset, to_device
from rocodet.datasets.paired import collate
from rocodet.models.detector import build_detector
from rocodet.variants import add_variant_arguments, configure_variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference-root")
    add_variant_arguments(parser)
    args = parser.parse_args()
    config = configure_variant(load_config(args.config), args)
    model = build_detector(config, reference_root(args.reference_root))
    load_weights(model, args.checkpoint)
    device = torch.device(args.device)
    model.to(device).eval()
    dataset = make_dataset(args.data_root, config["dataset"], "test")
    images, targets, rows = collate([dataset[args.sample_index]])
    images, _ = to_device(images, targets, device)
    predictions = model.predict(images, rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {"sample_id": rows[0]["sample_id"], "predictions": predictions},
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
