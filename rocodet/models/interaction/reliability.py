"""TMR input-quality prediction from detached encoder features."""

import torch
from torch import nn


class TypeMagnitudeReliability(nn.Module):
    def __init__(self):
        super().__init__()
        self.kind = self._head(6)
        self.severity = self._head(6)

    @staticmethod
    def _head(outputs):
        return nn.Sequential(
            nn.LayerNorm(768),
            nn.Linear(768, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, outputs),
        )

    def forward(self, features):
        pooled = torch.cat([x.detach().float().mean((-2, -1)) for x in features], -1)
        types, levels = self.kind(pooled), self.severity(pooled)
        clean_probability = types.softmax(-1)[:, 0]
        ordinal = torch.linspace(1.0, 0.0, 6, device=levels.device)
        severity_quality = (levels.softmax(-1) * ordinal).sum(-1)
        quality = clean_probability + (1.0 - clean_probability) * severity_quality
        return {"type_logits": types, "level_logits": levels, "quality": quality}
