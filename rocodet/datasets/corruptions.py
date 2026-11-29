"""Native-array native-array stress operators; RDM values are not physical dB."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, uniform_filter1d

RGB_TYPES = ("low_light", "overexposure", "mixed_noise", "motion_blur", "missing_rows")
RDM_TYPES = (
    "background_noise",
    "narrow_band_anomaly",
    "correlated_interference",
    "contrast_attenuation",
    "column_smoothing",
)
PARAMETERS = {
    "rgb_low_light_gain": [0.75, 0.575, 0.40, 0.33, 0.26],
    "rgb_low_light_gamma": [1.2, 1.5, 1.8, 2.05, 2.3],
    "rgb_overexposure_gain": [1.15, 1.375, 1.6, 2.1, 2.6],
    "rgb_noise_poisson_peak": [80, 55, 30, 20, 10],
    "rgb_noise_gaussian_sigma_uint8": [2, 4.5, 7, 11.5, 16],
    "rgb_motion_kernel_native_columns": [23, 31, 39, 47, 55],
    "rgb_missing_row_fraction": [0.05, 0.125, 0.20, 0.35, 0.50],
    "rdm_background_spread_factor": [0.05, 0.10, 0.15, 0.1875, 0.225],
    "rdm_narrowband_width_native_columns": [1, 2, 3, 4, 5],
    "rdm_narrowband_spread_factor": [0.5, 0.75, 1.0, 1.5, 2.0],
    "rdm_interference_train_std_factor": [0.5, 1.0, 1.5, 2.0, 2.5],
    "rdm_above_median_gain": [0.8, 0.6, 0.4, 0.3125, 0.225],
    "rdm_column_smoothing_sigma": [0.5, 0.75, 1.0, 1.5, 2.0],
}


def _check(kind, level):
    if kind not in range(1, 6) or level not in range(1, 6):
        raise ValueError("Expected clean=(0,0) or type1..5 with level1..5")
    return level - 1


def corrupt_rgb(image, kind, level, seed):
    x = np.asarray(image)
    if x.dtype != np.uint8 or x.ndim != 3 or x.shape[2] != 3:
        raise ValueError("Native uint8 HWC RGB required")
    if (kind, level) == (0, 0):
        return x.copy()
    i = _check(kind, level)
    rng = np.random.default_rng(seed)
    z = x.astype(np.float64) / 255
    if kind == 1:
        z = PARAMETERS["rgb_low_light_gain"][i] * z ** PARAMETERS["rgb_low_light_gamma"][i]
    elif kind == 2:
        z *= PARAMETERS["rgb_overexposure_gain"][i]
    elif kind == 3:
        peak = PARAMETERS["rgb_noise_poisson_peak"][i]
        sigma = PARAMETERS["rgb_noise_gaussian_sigma_uint8"][i]
        z = rng.poisson(z * peak) / peak + rng.normal(0, sigma / 255, z.shape)
    elif kind == 4:
        z = uniform_filter1d(
            z, size=PARAMETERS["rgb_motion_kernel_native_columns"][i], axis=1, mode="nearest"
        )
    else:
        rows = rng.permutation(z.shape[0])[
            : max(1, round(z.shape[0] * PARAMETERS["rgb_missing_row_fraction"][i]))
        ]
        z[rows] = 0
    return (np.clip(z, 0, 1) * 255 + 0.5).astype(np.uint8)


def corrupt_rdm(image, kind, level, seed, *, train_std):
    x = np.asarray(image)
    if x.ndim != 2 or x.dtype not in (np.float32, np.float64) or not np.isfinite(x).all():
        raise ValueError("Finite native float RDM required")
    if (kind, level) == (0, 0):
        return x.copy()
    i = _check(kind, level)
    rng = np.random.default_rng(seed)
    z = x.astype(np.float64, copy=True)
    background = float(np.median(z))
    spread = max(float(np.quantile(z, 0.95) - np.quantile(z, 0.05)), 1e-6)
    if kind == 1:
        z += rng.exponential(1, z.shape) * spread * PARAMETERS["rdm_background_spread_factor"][i]
    elif kind == 2:
        width = min(z.shape[1], PARAMETERS["rdm_narrowband_width_native_columns"][i])
        center = rng.random() * z.shape[1]
        left = min(z.shape[1] - width, max(0, round(center - width / 2)))
        z[:, left : left + width] += spread * PARAMETERS["rdm_narrowband_spread_factor"][i]
    elif kind == 3:
        if not np.isfinite(train_std) or train_std <= 0:
            raise ValueError("Positive TRAIN-only RDM std required")
        h, w = z.shape
        y, c = np.mgrid[:h, :w]
        raw = gaussian_filter(
            rng.exponential(1, size=z.shape), (max(1, h / 64), max(0.5, w / 32)), mode="reflect"
        )
        envelope = np.zeros_like(z)
        for _ in range(3):
            cy, cx = rng.uniform(0.1, 0.9, 2) * [h, w]
            envelope += np.exp(
                -0.5 * ((y - cy) / (0.14 * h)) ** 2 - 0.5 * ((c - cx) / (0.16 * w)) ** 2
            )
        field = raw * envelope
        field /= max(np.quantile(field, 0.95), 1e-12)
        z += field * train_std * PARAMETERS["rdm_interference_train_std_factor"][i]
    elif kind == 4:
        z = np.minimum(z, background) + PARAMETERS["rdm_above_median_gain"][i] * np.maximum(
            z - background, 0
        )
    else:
        z = gaussian_filter1d(
            z, PARAMETERS["rdm_column_smoothing_sigma"][i], axis=1, mode="reflect"
        )
    z = z.astype(x.dtype)
    if z.shape != x.shape or not np.isfinite(z).all():
        raise ValueError("Invalid corrupted native RDM")
    return z
