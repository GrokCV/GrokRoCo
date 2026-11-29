"""Exponential averages of parameters and floating batch-normalization buffers."""

import copy
import math

import torch


class ModelEMA:
    def __init__(self, model, decay=0.9999, ramp_updates=2000):
        self.model = copy.deepcopy(model).eval()
        self.decay = decay
        self.ramp_updates = ramp_updates
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, source, update):
        decay = self.decay * (1 - math.exp(-update / self.ramp_updates))
        parameters = dict(source.named_parameters())
        for name, target in self.model.named_parameters():
            value = parameters[name].detach()
            if parameters[name].requires_grad:
                target.mul_(decay).add_(value, alpha=1 - decay)
            else:
                target.copy_(value)
        buffers = dict(source.named_buffers())
        for name, target in self.model.named_buffers():
            value = buffers[name].detach()
            if torch.is_floating_point(target) and name.rsplit(".", 1)[-1] in (
                "running_mean",
                "running_var",
            ):
                target.mul_(decay).add_(value, alpha=1 - decay)
            else:
                target.copy_(value)
