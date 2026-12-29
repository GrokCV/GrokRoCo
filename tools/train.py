"""Train RoCoDet, a component ablation or an independent baseline."""

import argparse
import json
import os
from pathlib import Path

import torch

from rocodet.config import load_config, reference_root, training_seed
from rocodet.datasets.loader import make_dataset
from rocodet.engine.trainer import seed_everything, train
from rocodet.models.detector import build_detector
from rocodet.variants import add_variant_arguments, configure_variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--labels")
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference-root")
    parser.add_argument("--coco-checkpoint", default=os.environ.get("ROCODET_COCO_INIT"))
    parser.add_argument(
        "--backbone-checkpoint", help="RT-DETRv2 COCO weights for adapted R18 backbones"
    )
    parser.add_argument("--resume")
    parser.add_argument("--device", default="cuda:0")
    add_variant_arguments(parser)
    args = parser.parse_args()
    config = configure_variant(load_config(args.config), args)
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
    model = build_detector(
        config,
        reference_root(args.reference_root),
        None if args.resume else args.coco_checkpoint,
        None if args.resume else args.backbone_checkpoint,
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
