"""Fixed RGB affine perturbations with synchronized native-coordinate boxes."""

import copy
import hashlib
import math

import numpy as np
from PIL import Image

SPATIAL_TYPES = ("horizontal_translation", "vertical_translation", "rotation", "scaling")
FRACTIONS = (0.02, 0.04, 0.06, 0.08, 0.12)
DEGREES = (1, 2, 3, 4, 6)


def spatial_geometry(row, kind, level):
    width, height = row["rgb"]["native_size_wh"]
    key = row["sample_id"] + str(kind - 1 if kind <= 2 else kind)
    sign = 1 if hashlib.sha256(key.encode()).digest()[0] % 2 else -1
    value = sign * (DEGREES if kind == 3 else FRACTIONS)[level - 1]
    matrix = np.eye(3, dtype=np.float64)
    if kind <= 2:
        matrix[kind - 1, 2] = value * (width if kind == 1 else height)
    else:
        angle = math.radians(value) if kind == 3 else 0.0
        scale = 1 + value if kind == 4 else 1.0
        c, s = math.cos(angle) * scale, math.sin(angle) * scale
        matrix[:2, :2] = [[c, -s], [s, c]]
        center = np.array([width / 2, height / 2])
        matrix[:2, 2] = center - matrix[:2, :2] @ center
    return matrix


def clip_polygon(polygon, width, height):
    for axis, bound, lower in [(0, 0, True), (0, width, False), (1, 0, True), (1, height, False)]:
        if not len(polygon):
            break
        points = []
        previous = polygon[-1]
        prev_inside = previous[axis] >= bound if lower else previous[axis] <= bound
        for point in polygon:
            inside = point[axis] >= bound if lower else point[axis] <= bound
            if inside != prev_inside:
                fraction = (bound - previous[axis]) / (point[axis] - previous[axis])
                points.append(previous + fraction * (point - previous))
            if inside:
                points.append(point)
            previous, prev_inside = point, inside
        polygon = np.asarray(points)
    return polygon


def polygon_area(polygon):
    if len(polygon) < 3:
        return 0.0
    x, y = polygon.T
    return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2


def shift_rgb(rgb, row, kind, level):
    """Warp RGB and clip its boxes on the original canvas; keep every frame."""
    matrix = spatial_geometry(row, kind, level)
    width, height = row["rgb"]["native_size_wh"]
    transformed = copy.deepcopy(row)
    boxes, labels, retention = [], [], []
    for box, label in zip(row["rgb"]["boxes_xyxy"], row["rgb"]["labels"]):
        x1, y1, x2, y2 = box
        polygon = (np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]]) @ matrix.T)[:, :2]
        clipped = clip_polygon(polygon, width, height)
        visible_area = polygon_area(clipped)
        retention.append(float(visible_area / max(polygon_area(polygon), 1e-12)))
        if visible_area > 1e-9:
            low = np.clip(clipped.min(0), [0, 0], [width, height])
            high = np.clip(clipped.max(0), [0, 0], [width, height])
            boxes.append([*low.tolist(), *high.tolist()])
            labels.append(label)
    transformed["rgb"].update(
        boxes_xyxy=boxes, labels=labels, supervision="positive" if boxes else "negative"
    )
    transformed["spatial_retention"] = {
        "original_targets": len(retention),
        "below30": sum(ratio < 0.3 - 1e-9 for ratio in retention),
        "fully_out": sum(ratio <= 1e-9 for ratio in retention),
    }
    inverse = np.linalg.inv(matrix)
    warped = Image.fromarray(rgb).transform(
        (width, height),
        Image.Transform.AFFINE,
        tuple(inverse[:2].ravel()),
        Image.Resampling.BILINEAR,
        fillcolor=(0, 0, 0),
    )
    return np.asarray(warped), transformed
