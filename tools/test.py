"""Evaluate a published checkpoint on a complete validation or test split."""

import argparse
import json
from pathlib import Path

import torch

from rocodet.checkpoint import load_weights
from rocodet.config import load_config, reference_root
from rocodet.datasets.loader import make_dataset
from rocodet.engine.trainer import seed_everything
from rocodet.evaluation.evaluator import evaluate
from rocodet.models.detector import PairedDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--labels")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference-root")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error("Choose an empty output directory to keep evaluation artifacts unambiguous")
    config = load_config(args.config)
    seed_everything(config.get("seed", 0))
    model = PairedDetector(config, reference_root(args.reference_root))
    load_weights(model, args.checkpoint)
    device = torch.device(args.device)
    model.to(device).eval()
    dataset = make_dataset(
        args.data_root, config["dataset"], args.split, config.get("seed", 0), args.labels
    )
    result = evaluate(model, dataset, config["batch_size"], device, output)
    print(
        json.dumps(
            {
                side: {key: result["metrics"][side][key] for key in ("AP", "AP50", "AP75")}
                for side in ("rgb", "rdm")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
