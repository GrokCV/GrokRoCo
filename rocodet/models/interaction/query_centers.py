"""OQC query centers with two confidence-weighted refinement steps."""

import torch
from torch import nn
from torch.nn import functional as F


class ObjectQueryCenters(nn.Module):
    def __init__(self, dim=256, num_centers=3):
        super().__init__()
        self.seeds = nn.Parameter(torch.randn(num_centers, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)

    def forward(self, queries, confidence, valid):
        values = self.norm(queries.float())
        affinity = (
            torch.einsum(
                "bnc,kc->bnk", F.normalize(values, dim=-1), F.normalize(self.seeds.float(), dim=-1)
            )
            * 4.0
        )
        assignment = affinity.softmax(-1)
        base = assignment * confidence[:, :, None] * valid[:, None, None]
        weights = base
        for _ in range(2):
            mass = weights.sum(1)
            centers = torch.einsum("bnk,bnc->bkc", weights, values) / mass[..., None].clamp_min(
                1e-6
            )
            distance = (values[:, :, None] - centers[:, None]).square().mean(-1)
            weights = base / (1.0 + distance).sqrt()
        mass = weights.sum(1)
        centers = torch.einsum("bnk,bnc->bkc", weights, values) / mass[..., None].clamp_min(1e-6)
        return centers * valid[:, None, None], mass
