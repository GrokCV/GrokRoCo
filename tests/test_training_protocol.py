import json
from pathlib import Path

import pytest
import torch

from rocodet.config import training_seed
from rocodet.datasets.paired import DomainBatches
from rocodet.engine.schedule import learning_rate
from rocodet.engine.trainer import checkpoint_log_prefix
from rocodet.models.interaction.cooperation import ReliabilityGuidedCooperation
from rocodet.models.interaction.reliability import TypeMagnitudeReliability


def config():
    return json.loads(
        (Path(__file__).resolve().parents[1] / "configs/rocodet_carrada.json").read_text()
    )


def test_fresh_training_draws_a_seed(monkeypatch):
    values = iter([123, 456])
    monkeypatch.setattr("rocodet.config.secrets.randbits", lambda bits: next(values))
    assert training_seed({}) == 123
    assert training_seed({}) == 456


def test_resume_uses_checkpoint_seed(monkeypatch):
    def unexpected_draw(bits):
        raise AssertionError("Resume must not draw a new seed")

    monkeypatch.setattr("rocodet.config.secrets.randbits", unexpected_draw)
    assert training_seed({}, checkpoint_seed=42) == 42
    with pytest.raises(ValueError):
        training_seed({"seed": 7}, checkpoint_seed=42)


def test_shuffle_keeps_every_frame_and_short_tail():
    rows = [{"dataset_id": "CARRADA"} for _ in range(19)]
    batches = list(DomainBatches(rows, 8, 40, 1, True))
    assert [len(batch) for batch in batches] == [8, 8, 3]
    assert sorted(index for batch in batches for index in batch) == list(range(19))


def test_learning_rate_boundaries():
    cfg = config()
    assert learning_rate(2000, 22050, cfg) == pytest.approx(1e-4)
    assert learning_rate(10000, 22050, cfg) == pytest.approx(1e-4)
    assert learning_rate(22050, 22050, cfg) == pytest.approx(1e-5)


def test_quality_head_does_not_backpropagate_into_encoder():
    head = TypeMagnitudeReliability()
    features = [torch.randn(2, 256, 4, 4, requires_grad=True) for _ in range(3)]
    head(features)["type_logits"].sum().backward()
    assert all(feature.grad is None for feature in features)
    assert head.kind[-1].weight.grad is not None


def test_cooperation_detaches_donor_queries():
    module = ReliabilityGuidedCooperation(3, config()).eval()
    torch.nn.init.normal_(module.out_proj.weight, std=0.01)
    queries = {side: torch.randn(2, 50, 256, requires_grad=True) for side in ("rgb", "rdm")}
    logits = {side: torch.randn(2, 50, 3) for side in queries}
    features = {side: [torch.randn(2, 256, 4, 4) for _ in range(3)] for side in queries}
    output, _ = module(queries, logits, features)
    output["rgb"].sum().backward()
    assert queries["rgb"].grad is not None
    assert queries["rdm"].grad is None


def test_zero_initialized_messages_preserve_queries():
    module = ReliabilityGuidedCooperation(3, config()).eval()
    queries = {side: torch.randn(1, 50, 256) for side in ("rgb", "rdm")}
    logits = {side: torch.randn(1, 50, 3) for side in queries}
    features = {side: [torch.randn(1, 256, 4, 4) for _ in range(3)] for side in queries}
    outputs, _ = module(queries, logits, features)
    for side, query in queries.items():
        torch.testing.assert_close(outputs[side], query, rtol=0, atol=0)


def test_resume_ignores_only_an_unfinished_trailing_log_record(tmp_path):
    path = tmp_path / "updates.jsonl"
    path.write_text('{"update": 1}\n{"update": 2}\n{"update":', encoding="utf-8")
    assert checkpoint_log_prefix(path, "update", 1) == [{"update": 1}]
    path.write_text('{"update":\n{"update": 2}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        checkpoint_log_prefix(path, "update", 2)
