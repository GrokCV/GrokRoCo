"""Single-device FP32 training, EMA validation and epoch-boundary resume."""

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from rocodet.checkpoint import capture_rng, cpu_state, restore_rng, save_checkpoint
from rocodet.datasets.loader import make_loader, to_device
from rocodet.evaluation.evaluator import evaluate

from .ema import ModelEMA
from .schedule import learning_rate


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def append_record(path, record):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def dataset_signature(dataset):
    payload = json.dumps({"rows": dataset.rows, "statistics": dataset.stats}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def checkpoint_log_prefix(path, field, limit):
    lines = path.read_text(encoding="utf-8").splitlines()
    records = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break
            raise
        if record[field] <= limit:
            records.append(record)
    return records


@torch.no_grad()
def validation_loss(model, dataset, batch_size, device):
    # The native criterion needs training decoder outputs, while normalization
    # statistics and dropout must remain fixed during validation.
    rng = capture_rng()
    flags = {module: module.training for module in model.modules()}
    total, samples = 0.0, 0
    try:
        torch.manual_seed(0)
        model.train()
        for module in model.modules():
            if isinstance(module, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout)):
                module.eval()
        for images, targets, rows in make_loader(dataset, batch_size):
            images, targets = to_device(images, targets, device)
            value = sum(model.losses(images, targets).values())
            total += float(value) * len(rows)
            samples += len(rows)
    finally:
        for module, flag in flags.items():
            module.training = flag
        restore_rng(rng)
    return total / samples


def train(model, train_data, val_data, config, output, device, resume=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()) and resume is None:
        raise FileExistsError("Choose a fresh output directory or use --resume")
    output.mkdir(parents=True, exist_ok=True)
    model.to(device)
    groups = [
        {
            "params": [p for p in model.parameters() if p.requires_grad and p.ndim > 1],
            "weight_decay": config["weight_decay"],
        },
        {
            "params": [p for p in model.parameters() if p.requires_grad and p.ndim <= 1],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(groups, lr=config["learning_rate"], betas=(0.9, 0.999), eps=1e-8)
    ema = ModelEMA(model, config["ema_decay"], config["ema_ramp_updates"])
    steps_per_epoch = math.ceil(len(train_data) / config["batch_size"])
    total_updates = config["epochs"] * steps_per_epoch
    data_signature = {
        "train": dataset_signature(train_data),
        "validation": dataset_signature(val_data),
    }
    update, first_epoch, best_score, best_epoch, best_state = 0, 1, -1.0, None, None
    if resume:
        state = torch.load(resume, map_location=device, weights_only=False)
        if (
            state["config"] != config
            or state["steps_per_epoch"] != steps_per_epoch
            or state["data_signature"] != data_signature
        ):
            raise ValueError("Resume requires matching model, training and dataset configuration")
        model.load_state_dict(state["model"], strict=True)
        ema.model.load_state_dict(state["ema"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        update, first_epoch = state["updates"], state["epoch"] + 1
        best_score, best_epoch, best_state = (
            state["best_score"],
            state["best_epoch"],
            state["best_model"],
        )
        restore_rng(state["rng"])
        source = Path(resume).parent
        for filename, field, limit in (
            ("epochs.jsonl", "epoch", first_epoch - 1),
            ("updates.jsonl", "update", update),
        ):
            path = source / filename
            if path.exists():
                records = checkpoint_log_prefix(path, field, limit)
                (output / filename).write_text(
                    "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
                )
        if best_state is not None:
            save_checkpoint(
                output / "best.pt",
                {
                    "model": best_state,
                    "config": config,
                    "epoch": best_epoch,
                    "validation_score": best_score,
                },
            )
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for epoch in range(first_epoch, config["epochs"] + 1):
        model.train()
        total_loss, samples = 0.0, 0
        for images, targets, rows in make_loader(train_data, config["batch_size"], epoch):
            images, targets = to_device(images, targets, device)
            optimizer.zero_grad(set_to_none=True)
            rate = learning_rate(update + 1, total_updates, config)
            for group in optimizer.param_groups:
                group["lr"] = rate
            parts = model.losses(images, targets)
            loss = sum(parts.values())
            if not torch.isfinite(loss):
                raise FloatingPointError("Training loss is not finite")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["clip_grad_norm"], error_if_nonfinite=True
            )
            optimizer.step()
            update += 1
            ema.update(model, update)
            value = float(loss.detach())
            total_loss += value * len(rows)
            samples += len(rows)
            append_record(
                output / "updates.jsonl",
                {
                    "epoch": epoch,
                    "update": update,
                    "loss": value,
                    "lr": rate,
                    "gradient_norm": float(norm),
                    "batch_size": len(rows),
                    "components": {key: float(v.detach()) for key, v in parts.items()},
                },
            )
        if samples != len(train_data):
            raise RuntimeError("Training did not consume every frame exactly once")
        val = evaluate(ema.model, val_data, config["batch_size"], device)
        score = sum(val["metrics"][side]["AP50"] for side in ("rgb", "rdm")) / 2
        val_loss = validation_loss(ema.model, val_data, config["batch_size"], device)
        if not math.isfinite(score) or not math.isfinite(val_loss):
            raise FloatingPointError("Validation produced a nonfinite result")
        if score > best_score:
            best_score, best_epoch, best_state = score, epoch, cpu_state(ema.model)
            save_checkpoint(
                output / "best.pt",
                {"model": best_state, "config": config, "epoch": epoch, "validation_score": score},
            )
        append_record(
            output / "epochs.jsonl",
            {
                "epoch": epoch,
                "updates": update,
                "train_loss": total_loss / samples,
                "val_loss": val_loss,
                "validation_score": score,
                "validation": val["metrics"],
                "best_epoch": best_epoch,
            },
        )
        save_checkpoint(
            output / "last.pt",
            {
                "model": cpu_state(model),
                "ema": cpu_state(ema.model),
                "optimizer": optimizer.state_dict(),
                "config": config,
                "epoch": epoch,
                "updates": update,
                "steps_per_epoch": steps_per_epoch,
                "data_signature": data_signature,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "best_model": best_state,
                "rng": capture_rng(),
            },
        )
        print(
            f"Epoch {epoch}/{config['epochs']} | loss {total_loss / samples:.4f} | val AP50 {score:.4f} | best epoch {best_epoch}",
            flush=True,
        )
    return {
        "epochs": config["epochs"],
        "updates": update,
        "best_epoch": best_epoch,
        "best_validation_ap50": best_score,
    }
