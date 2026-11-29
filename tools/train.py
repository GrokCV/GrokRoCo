"""Train RoCoDet or the independent dual-stream RT-DETRv2 baseline."""

import argparse
import json
import os
from pathlib import Path

import torch

from rocodet.config import load_config, reference_root, training_seed
from rocodet.datasets.loader import make_dataset
from rocodet.engine.trainer import seed_everything, train
from rocodet.models.detector import PairedDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--labels")
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference-root")
    parser.add_argument("--coco-checkpoint", default=os.environ.get("ROCODET_COCO_INIT"))
    parser.add_argument("--resume")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = load_config(args.config)
    if not args.resume and (not args.coco_checkpoint or not Path(args.coco_checkpoint).is_file()):
        parser.error("Fresh training requires --coco-checkpoint pointing to official COCO weights")
    checkpoint_seed = None
    if args.resume:
        checkpoint_seed = torch.load(args.resume, map_location="cpu", weights_only=False)["config"][
            "seed"
        ]
    config["seed"] = training_seed(config, checkpoint_seed)
    print(f"Training seed: {config['seed']}", flush=True)
    seed_everything(config["seed"])
    model = PairedDetector(
        config, reference_root(args.reference_root), None if args.resume else args.coco_checkpoint
    )
    training = make_dataset(args.data_root, config["dataset"], "train", config["seed"], args.labels)
    validation = make_dataset(
        args.data_root, config["dataset"], "validation", config["seed"], args.labels
    )
    result = train(
        model, training, validation, config, args.output, torch.device(args.device), args.resume
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
