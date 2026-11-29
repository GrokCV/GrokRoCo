"""Linear warmup, a constant plateau and cosine decay, indexed by updates."""

import math


def learning_rate(update, total_updates, config):
    warmup = config["warmup_updates"]
    peak = config["learning_rate"]
    if warmup and update <= warmup:
        return peak * update / warmup
    boundary = math.floor(config["cosine_start"] * total_updates + 1e-9)
    if update <= boundary:
        return peak
    progress = (update - boundary) / max(1, total_updates - boundary)
    minimum = config["min_learning_rate"]
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * progress))
