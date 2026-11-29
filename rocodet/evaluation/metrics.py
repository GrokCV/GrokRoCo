"""Standard COCO metrics and separately named fixed-threshold counts."""

import contextlib
import io
import json
import math
from pathlib import Path

import numpy as np

from rocodet.datasets.schema import ACTIVE, CLASSES

METRICS_VERSION = "coco100-fixed025-20261115-v1"


def ground_truth(rows, side):
    active = ACTIVE[rows[0]["dataset_id"]]
    images, annotations = [], []
    for row in rows:
        item = row[side]
        width, height = item["native_size_wh"]
        assert item["supervision"] != "ignore"
        images.append({"id": row["image_id"], "width": width, "height": height})
        for box, label in zip(item["boxes_xyxy"], item["labels"]):
            x, y, x2, y2 = map(float, box)
            assert x2 > x and y2 > y
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": row["image_id"],
                    "category_id": active.index(label) + 1,
                    "bbox": [x, y, x2 - x, y2 - y],
                    "area": (x2 - x) * (y2 - y),
                    "iscrowd": 0,
                }
            )
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": CLASSES[label]} for i, label in enumerate(active)],
        "info": {},
        "licenses": [],
    }


def finite_mean(values):
    values = np.asarray(values)
    valid = values[values > -1]
    return float(valid.mean()) if valid.size else None


def counts_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "precision": precision,
        "recall": recall,
        "F1": f1,
    }


def operating_point(ev, gt, predictions):
    per_class, positive_images = {}, set()
    for category in gt["categories"]:
        category_id = category["id"]
        tp, fp, gt_count = 0, 0, 0
        for image in ev.evalImgs:
            if image is None or image["category_id"] != category_id:
                continue
            if list(image["aRng"]) != list(ev.params.areaRng[0]) or image["maxDet"] != 100:
                continue
            gt_ignore = np.asarray(image["gtIgnore"], dtype=bool)
            gt_count += int((~gt_ignore).sum())
            if (~gt_ignore).any():
                positive_images.add(image["image_id"])
            keep = np.asarray(image["dtScores"]) >= 0.25
            ignore = np.asarray(image["dtIgnore"][0], dtype=bool)
            matched = np.asarray(image["dtMatches"][0]) > 0
            tp += int((keep & ~ignore & matched).sum())
            fp += int((keep & ~ignore & ~matched).sum())
        per_class[str(category_id)] = dict(
            name=category["name"], gt_count=gt_count, **counts_metrics(tp, fp, gt_count - tp)
        )
    micro = counts_metrics(
        sum(row["TP"] for row in per_class.values()),
        sum(row["FP"] for row in per_class.values()),
        sum(row["FN"] for row in per_class.values()),
    )
    eligible = [row for row in per_class.values() if row["gt_count"] > 0]
    macro = {
        key: float(np.mean([row[key] for row in eligible])) if eligible else None
        for key in ("precision", "recall", "F1")
    }
    predicted_counts = {}
    for prediction in predictions:
        if prediction["score"] >= 0.25:
            image_id = prediction["image_id"]
            predicted_counts[image_id] = predicted_counts.get(image_id, 0) + 1
    empty = {image["id"] for image in gt["images"]} - positive_images
    empty_fp = sum(predicted_counts.get(image_id, 0) > 0 for image_id in empty)
    image_tp = sum(predicted_counts.get(image_id, 0) > 0 for image_id in positive_images)
    return {
        "score_threshold": 0.25,
        "iou_threshold": 0.5,
        "matching": "COCO class-aware score-greedy",
        "zero_denominator_policy": "box P/R/F1=0; absent eligible macro or empty frames=null",
        "per_class": per_class,
        "micro": micro,
        "macro_over_classes_with_gt": macro,
        "image_level": {
            "positive_frames": len(positive_images),
            "positive_frame_TP": image_tp,
            "positive_frame_FN": len(positive_images) - image_tp,
            "empty_frames": len(empty),
            "empty_frame_TN": len(empty) - empty_fp,
            "empty_frames_with_predictions": empty_fp,
            "predictions_on_empty_frames": sum(
                predicted_counts.get(image_id, 0) for image_id in empty
            ),
            "empty_frame_false_positive_rate": empty_fp / len(empty) if empty else None,
        },
    }


def nullable_array(value):
    array = np.asarray(value)
    return np.where(array < 0, None, array).tolist()


def coco_metrics(gt, pred, pr_path=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    for prediction in pred:
        assert math.isfinite(prediction["score"]) and 0 <= prediction["score"] <= 1
        assert all(math.isfinite(value) for value in prediction["bbox"])
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = gt
        truth.createIndex()
        if pred:
            result = truth.loadRes(pred)
        else:
            result = COCO()
            result.dataset = dict(gt, annotations=[])
            result.createIndex()
        ev = COCOeval(truth, result, "bbox")
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
    precision, recall = ev.eval["precision"], ev.eval["recall"]

    def ap(index=None, area=0, category=None):
        values = precision[:, :, :, area, -1]
        if category is not None:
            values = values[:, :, category]
        if index is not None:
            values = values[index]
        return finite_mean(values)

    def ar(limit, category=None):
        values = recall[:, :, 0, ev.params.maxDets.index(limit)]
        if category is not None:
            values = values[:, category]
        return finite_mean(values)

    iou_keys = [f"{value:.2f}" for value in ev.params.iouThrs]
    metrics = {
        "metrics_version": METRICS_VERSION,
        "AP": ap(),
        "AP50": ap(0),
        "AP75": ap(5),
        "AP90": ap(8),
        "AP95": ap(9),
        "AP_small": ap(area=1),
        "AP_medium": ap(area=2),
        "AP_large": ap(area=3),
        "AP_each_iou": {key: ap(i) for i, key in enumerate(iou_keys)},
        "AR1": ar(1),
        "AR10": ar(10),
        "AR100": ar(100),
        "max_detections": 100,
        "max_detections_protocol": [1, 10, 100],
        "per_class": {},
    }
    by_id = {category["id"]: category for category in gt["categories"]}
    for index, category_id in enumerate(ev.params.catIds):
        metrics["per_class"][str(category_id)] = {
            "name": by_id[category_id]["name"],
            "AP": ap(category=index),
            "AP50": ap(0, category=index),
            "AP75": ap(5, category=index),
            "AP90": ap(8, category=index),
            "AP95": ap(9, category=index),
            "AP_each_iou": {key: ap(i, category=index) for i, key in enumerate(iou_keys)},
            "AR1": ar(1, index),
            "AR10": ar(10, index),
            "AR100": ar(100, index),
        }
    metrics["fixed_operating_point"] = operating_point(ev, gt, pred)
    curves = {
        "dimensions": ["iou", "recall_threshold", "category"],
        "iou_thresholds": ev.params.iouThrs.tolist(),
        "recall_thresholds": ev.params.recThrs.tolist(),
        "category_ids": [int(value) for value in ev.params.catIds],
        "area": "all",
        "max_detections": 100,
        "precision": nullable_array(precision[:, :, :, 0, -1]),
        "threshold_scores": nullable_array(ev.eval["scores"][:, :, :, 0, -1]),
        "undefined_value": None,
    }
    if pr_path is not None:
        Path(pr_path).write_text(json.dumps(curves, allow_nan=False), encoding="utf-8")
        metrics["pr_curve_file"] = Path(pr_path).name
    else:
        metrics["pr_curve"] = curves
    return metrics
