"""Upstream imports must not replace the benchmark evaluation backend."""

from pathlib import Path

import pytest

from rocodet.evaluation.metrics import coco_metrics
from rocodet.models.rtdetr import load_upstream


def test_upstream_preserves_coco_matches():
    root = Path(__file__).resolve().parents[1] / "third_party/RT-DETR/rtdetrv2_pytorch"
    if not root.is_dir():
        pytest.skip("Download official RT-DETR to test its import integration")
    from pycocotools.cocoeval import COCOeval

    load_upstream(root)
    from pycocotools.cocoeval import COCOeval as after_import

    assert after_import is COCOeval
    gt = {
        "images": [{"id": 1, "width": 100, "height": 100}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 20, 20],
                "area": 400,
                "iscrowd": 0,
            }
        ],
        "categories": [{"id": 1, "name": "object"}],
        "info": {},
        "licenses": [],
    }
    pred = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9}]
    metrics = coco_metrics(gt, pred)
    point = metrics["fixed_operating_point"]
    assert metrics["AP50"] == pytest.approx(1)
    assert point["micro"]["TP"] == 1
    assert point["per_class"]["1"]["gt_count"] == 1
    assert point["image_level"]["empty_frames"] == 0
    missing = coco_metrics(gt, [])
    assert missing["fixed_operating_point"]["micro"]["FN"] == 1
