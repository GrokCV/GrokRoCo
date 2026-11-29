"""Scene-Prior Mining (SPM): class counts and native position–area distributions."""

import torch
from torch import nn
from torch.nn import functional as F


def mlp(in_features, out_features, hidden=256):
    return nn.Sequential(nn.Linear(in_features, hidden), nn.SiLU(), nn.Linear(hidden, out_features))


class ScenePriorMining(nn.Module):
    def __init__(self, classes, cells=16):
        super().__init__()
        self.classes = classes
        self.cells = cells
        self.encode = mlp(257, 256)
        self.count = nn.Linear(256, classes)
        self.scale = nn.Linear(256, classes * cells)
        nn.init.constant_(self.count.bias, -2.0)

    def forward(self, queries, confidence):
        features = torch.cat([queries, confidence.detach().log1p().unsqueeze(-1)], -1)
        encoded = self.encode(features)
        counts = F.softplus(self.count(encoded)).sum(1)
        logits = self.scale(encoded.mean(1)).reshape(-1, self.classes, self.cells)
        return {"counts": counts, "scale_logits": logits, "scale": logits.softmax(-1)}


def distribution_target(boxes, position_edges, area_edges):
    position = torch.bucketize(boxes[:, 1].contiguous(), position_edges[1:-1].contiguous())
    log_area = (boxes[:, 2] * boxes[:, 3]).clamp_min(1e-8).log()
    area = torch.bucketize(log_area.contiguous(), area_edges[1:-1].contiguous())
    bins = len(area_edges) - 1
    histogram = torch.bincount(
        position * bins + area, minlength=(len(position_edges) - 1) * bins
    ).float()
    return histogram / histogram.sum()
