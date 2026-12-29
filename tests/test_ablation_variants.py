"""Component switches must preserve local losses and disable only the requested paths."""

import json
from pathlib import Path

import pytest
import torch

from rocodet.models.interaction.cooperation import ReliabilityGuidedCooperation
from rocodet.variants import ABLATIONS


@pytest.mark.parametrize("variant", ABLATIONS)
def test_component_paths(variant):
    config = Path(__file__).resolve().parents[1] / "configs/rocodet_carrada.json"
    config = json.loads(config.read_text(encoding="utf-8"))
    model = ReliabilityGuidedCooperation(3, dict(config, ablation=variant))
    sides = ("rgb", "rdm")
    queries = {s: torch.randn(1, 50, 256, requires_grad=True) for s in sides}
    logits = {s: torch.randn(1, 50, 3) for s in sides}
    features = {s: [torch.randn(1, 256, 2, 2) for _ in range(3)] for s in sides}
    target = {
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([[0.4, 0.5, 0.2, 0.1]]),
        "type": 1,
        "level": 3,
    }
    outputs, losses = model(queries, logits, features, {s: [target] for s in sides})
    active = ABLATIONS[variant]
    assert (model.oqc is not None) == ("oqc" in active)
    for s in sides:
        assert (s + "/quality_type" in losses) == ("tmr" in active)
        assert (s + "/quality_level" in losses) == ("tmr" in active)
        assert (s + "/count" in losses) == ("spm" in active)
        assert (s + "/position_area" in losses) == ("spm" in active)
        if "rcqi" not in active:
            assert outputs[s] is queries[s]
    (sum(losses.values()) + outputs["rgb"].sum()).backward()
    if "rcqi" in active:
        assert model.out_proj.weight.grad.abs().sum() > 0
    if "tmr" in active:
        assert model.tmr["rgb"].kind[-1].weight.grad is not None
    if "spm" in active:
        assert model.spm["rgb"].count.weight.grad is not None
