"""Measure paired detector parameters, core GFLOPs and inference throughput (Table 3)."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.profiler import ProfilerActivity, profile

from rocodet.checkpoint import load_weights
from rocodet.config import load_config, reference_root
from rocodet.models.detector import build_detector
from rocodet.variants import add_variant_arguments, configure_variant

CORE_OPS = {"aten::conv2d", "aten::mm", "aten::bmm", "aten::addmm", "aten::matmul"}


def synthetic_pair(device):
    generator = torch.Generator(device=device).manual_seed(20261117)
    images = {
        "rgb": torch.randn(1, 3, 640, 640, generator=generator, device=device),
        "rdm": torch.randn(1, 1, 512, 256, generator=generator, device=device),
    }
    row = {"sample_id": "benchmark", "image_id": 0}
    for side, tensor in images.items():
        row[side] = {"native_size_wh": list(tensor.shape[-2:][::-1])}
    return images, [row]


def profile_flops(model, images, rows):
    # Operator shapes and FLOPs are recorded on the host, including for CUDA dispatch.
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True, with_flops=True) as trace:
        model.predict(images, rows)
    counts = {
        event.key: int(event.flops)
        for event in trace.key_averages()
        if event.key in CORE_OPS and event.flops
    }
    if not counts:
        raise RuntimeError("PyTorch reported no FLOPs for the requested operators")
    return counts


@torch.inference_mode()
def benchmark(model, device, warmup, repeats):
    images, rows = synthetic_pair(device)
    for _ in range(warmup):
        model.predict(images, rows)

    elapsed = 0.0
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        model.predict(images, rows)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed += perf_counter() - start

    # Profile a separate call to keep instrumentation outside the timed region.
    flops = profile_flops(model, images, rows)
    parameters = sum(p.numel() for p in model.parameters())
    return {
        "parameters": parameters,
        "parameters_m": parameters / 1e6,
        "core_gflops": sum(flops.values()) / 1e9,
        "core_flops_by_operator": flops,
        "mean_latency_ms": elapsed * 1000 / repeats,
        "fps": repeats / elapsed,
        "warmup": warmup,
        "repeats": repeats,
        "input_shapes": {side: list(x.shape) for side, x in images.items()},
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "precision": "FP32",
        "torch_version": torch.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-root")
    parser.add_argument("--device", default="cuda:0", help="CUDA device or cpu")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--output", type=Path, help="Optional JSON result file")
    add_variant_arguments(parser)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be nonnegative and --repeats must be positive")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("--device must be cpu or a CUDA device")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use --device cpu for a CPU run.")
        if device.index is not None:
            torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = True

    config = configure_variant(load_config(args.config), args)
    model = build_detector(config, reference_root(args.reference_root))
    load_weights(model, args.checkpoint)
    model.to(device).float().eval()
    result = {
        "model": config["model"],
        "dataset": config["dataset"],
        "ablation": config.get("ablation"),
        "checkpoint": args.checkpoint.name,
        **benchmark(model, device, args.warmup, args.repeats),
    }
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
