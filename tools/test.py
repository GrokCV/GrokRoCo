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
from rocodet.evaluation.robustness import evaluate_robustness
from rocodet.models.detector import build_detector
from rocodet.variants import add_variant_arguments, configure_variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--labels")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--protocol", choices=("clean", "corruption", "spatial"), default="clean")
    parser.add_argument(
        "--level", type=int, choices=range(1, 6), help="Run only this severity level"
    )
    parser.add_argument("--reference-root")
    parser.add_argument("--device", default="cuda:0")
    add_variant_arguments(parser)
    args = parser.parse_args()
    if args.protocol == "clean" and args.level is not None:
        parser.error("--level requires a robustness protocol")
    if args.protocol != "clean" and args.split != "test":
        parser.error("Robustness protocols use the test split")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error("Choose an empty output directory to keep evaluation artifacts unambiguous")
    config = configure_variant(load_config(args.config), args)
    seed_everything(config.get("seed", 0))
    model = build_detector(config, reference_root(args.reference_root))
    load_weights(model, args.checkpoint)
    device = torch.device(args.device)
    model.to(device).eval()

    def dataset_for(transform=None):
        return make_dataset(
            args.data_root,
            config["dataset"],
            args.split,
            config.get("seed", 0),
            args.labels,
            evaluation_transform=transform,
        )

    if args.protocol != "clean":
        evaluate_robustness(
            model, dataset_for, config["batch_size"], device, output, args.protocol, args.level
        )
        return

    result = evaluate(model, dataset_for(), config["batch_size"], device, output)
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
