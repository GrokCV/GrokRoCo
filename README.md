<div align="center">

# GrokRoCo
### Towards Projection-Free Radar–Optical Co-Detection

**RoCoDet · RoCo-Bench · Native RGB & RDM Detection**

Xuanze Jiang · Changhao Wang · Boyang Li · Weidong Sheng · Kehua Guo · Yimian Dai

[![Code license](https://img.shields.io/badge/Code-MIT-16806A)](LICENSE)
![Paper](https://img.shields.io/badge/arXiv-coming%20soon-B31B1B)

[🚀 Quick start](#quick-start) · [🧭 Overview](#overview) · [🏗️ Architecture](#architecture) · [🗂️ RoCo-Bench](#benchmark) · [🧪 Experiments](docs/experiments.md) · [📚 Citation](#citation)

</div>

<a id="overview"></a>
## 🧭 Overview

**GrokRoCo** provides the PyTorch implementation of **RoCoDet**, a query-based model that exchanges information between RGB and range-Doppler observations while predicting boxes in each modality's native coordinates, without requiring an explicit cross-modal spatial projection.

- **Two native outputs:** RGB boxes and RDM boxes from synchronized observations.
- **Structured cooperation:** scene priors, object-query centers and quality-guided query interaction.
- **A paired benchmark:** 16,628 RGB–RDM frame pairs across three separately trained and evaluated datasets.
- **Paper experiments:** [11 independent baselines and 8 component ablations](docs/experiments.md) with shared training and evaluation commands.

The arXiv link and our BibTeX entry will be added when available.

<a id="quick-start"></a>
## 🚀 Quick start

### 1. Install

Validated environment: **Linux, Python 3.10, PyTorch 2.1.2 (CUDA 12.1 build), torchvision 0.16.2 and NumPy 1.26.4**. The six RoCoDet and RT-DETRv2 checkpoints were tested on CPU in this environment. See [baseline dependencies](docs/experiments.md#optional-dependencies) for the other detectors.

```bash
conda create -n rocodet python=3.10 -y
conda activate rocodet
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.4
```

For a CPU-only installation, replace `cu121` with `cpu`. Use a build compatible with your hardware; see the [official installation matrix](https://pytorch.org/get-started/previous-versions/). Then install GrokRoCo:

```bash
git clone https://github.com/GrokCV/GrokRoCo.git
cd GrokRoCo
python -m pip install -e .
```

Download the official RT-DETR implementation at the supported revision:

```bash
git clone https://github.com/lyuwenyu/RT-DETR.git third_party/RT-DETR
git -C third_party/RT-DETR checkout 29320b6
```

The expected decoder file is `third_party/RT-DETR/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py`. For an alternative location, pass `--reference-root` or set `ROCODET_REFERENCE_ROOT` to the `rtdetrv2_pytorch` directory containing `src/`.

### 2. Download data and weights

| Archive | Download | Access code | Extract to |
| --- | --- | --- | --- |
| RoCo-Bench.zip | [Baidu Netdisk](https://pan.baidu.com/s/16C46VuurpKhpvMteIhplYw) | `6nkq` | `data/` |
| checkpoints.zip (RoCoDet and RT-DETRv2) | [Baidu Netdisk](https://pan.baidu.com/s/1edCvtbGIrHr0KjsQQ_IUzg) | `vecg` | Repository root |

The archives include their top-level folders. The resulting paths should be `data/RoCo-Bench/` and `checkpoints/`, without an extra nested folder.

**[Data placement →](data/README.md)** · **[Checkpoints and log coverage →](checkpoints/README.md)**

The expanded bundle contains the 36 main-table checkpoints and 60 experiment records. Its download link is pending.

Dataset-specific redistribution conditions remain in effect; FloW-RI and RADIal permission confirmation is pending. See [sources and terms](data/SOURCES.md).

### 3. Predict one pair

A real CARRADA pair is included in [examples/](examples/README.md). Download the corresponding checkpoint, then run:

```bash
python tools/inference.py \
  --config configs/rocodet_carrada.json \
  --checkpoint checkpoints/RoCoDet/CARRADA/RoCoDet_CARRADA_best_epoch_20261115.pt \
  --data-root examples/RoCo-Bench \
  --device cpu \
  --output work_dirs/example_carrada.json
```

The output contains RGB and RDM boxes in native coordinates. Use `--device cuda:0` for a GPU. FloW-RI and RADIal sample downloads remain pending redistribution permission.

<details>
<summary>✅ Expected output</summary>

`work_dirs/example_carrada.json` contains `sample_id` and separate `rgb`/`rdm` prediction lists. The example below shows the first prediction per modality from the verified CPU run; values are rounded. The full output contains 50 candidates per modality, including low-confidence predictions.

```json
{
  "sample_id": "CARRADA/2019-09-16-13-25-35/000039",
  "predictions": {
    "rgb": [
      {
        "image_id": 6068,
        "category_id": 3,
        "bbox": [2.3038, 361.3936, 196.7617, 356.8604],
        "score": 0.936
      }
    ],
    "rdm": [
      {
        "image_id": 6068,
        "category_id": 3,
        "bbox": [0.9226, 11.943, 33.378, 23.736],
        "score": 0.8076
      }
    ]
  }
}
```

`bbox` uses `[x, y, width, height]` in native pixels. `category_id` is 1-based within the dataset's active classes; it is not the global label ID. Floating-point results may vary slightly across environments.

</details>

<a id="architecture"></a>
## 🏗️ RoCoDet architecture

<p align="center">
  <a href="figures/architecture.pdf"><img src="figures/architecture.png" alt="RoCoDet architecture with two native detection branches, SPM, OQC, RCQI and TMR" width="1000"></a>
</p>

<p align="center">
  <a href="figures/architecture.pdf">📄 Original PDF</a> ·
  <a href="figures/query-interaction.pdf">🔎 Query interaction</a> ·
  <a href="figures/paradigms.pdf">↔ Detection paradigms</a>
</p>

**SPM** estimates local position–area distributions and class counts. **OQC** condenses source queries into query centers. **RCQI** retrieves complementary source information, while **TMR** estimates input quality to scale cross-modal messages. Receiver-local position–area evidence uses a separate gate.

| Configuration prefix | Model |
| --- | --- |
| `rocodet` | RoCoDet with scene priors and reliability-guided cooperation |
| `rtdetrv2` | Two independent RT-DETRv2-R18 branches |

<a id="benchmark"></a>
## 🗂️ RoCo-Bench

RoCo-Bench adapts three existing datasets to paired detection in native RGB and RDM coordinates. It provides paired-sample selection, adapted annotations and fixed train/validation/test splits; it is not an unchanged release of the source datasets.

<p align="center">
  <a href="figures/benchmark.pdf"><img src="figures/benchmark.png" alt="RoCo-Bench paired samples; open the PDF for full detail" width="600"></a>
</p>

[📄 Original dataset figure PDF](figures/benchmark.pdf)

Examples from FloW-RI (top), CARRADA (middle) and RADIal (bottom). Boxes are shown in their respective modalities. The paper figure uses display crops and resizing; RDM brightness is not comparable across datasets.

| Dataset | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| CARRADA | 3,527 | 765 | 738 | 5,030 |
| FloW-RI | 2,339 | 533 | 557 | 3,429 |
| RADIal | 6,162 | 984 | 1,023 | 8,169 |

## 🧪 Paper experiments

| Experiment | Run option | Guide |
| --- | --- | --- |
| RoCoDet | `--config configs/rocodet_carrada.json` | [Quick start](#quick-start) |
| Independent detectors | `--baseline`, e.g. `faster_rcnn` | [All 11 baselines](docs/experiments.md#independent-detectors-table-2) |
| Component ablations | `--ablation`, e.g. `no-tmr` | [All 8 variants](docs/experiments.md#component-ablations-table-5) |

## 🏋️ Training

For RoCoDet, its ablations and RT-DETRv2, obtain `rtdetrv2_r18vd_120e_coco_rerun_48.1.pth` from the [official model links](https://github.com/lyuwenyu/RT-DETR/tree/29320b6/rtdetrv2_pytorch). It initializes both detection branches.

```bash
python tools/train.py \
  --config configs/rocodet_flowri.json \
  --data-root data/RoCo-Bench \
  --coco-checkpoint checkpoints/pretrained/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth \
  --output work_dirs/rocodet_flowri
```

Use `configs/rtdetrv2_flowri.json` for the independent baseline. The other dataset suffixes are `carrada` and `radial`.

Training uses FP32, AdamW, gradient clipping, EMA, linear warmup, a learning-rate plateau and final cosine decay. Sampling shuffles without replacement and retains the final short batch. RGB flipping and single-modality synthetic degradation are applied during training.

Logs include `updates.jsonl` and `epochs.jsonl`, recording losses, learning rates and validation metrics. The best EMA checkpoint is selected by mean validation AP50, retaining the earliest tie.

<details>
<summary>↩️ Resume training</summary>

`last.pt` contains model, EMA, optimizer and random states for epoch-boundary resume. `best.pt` contains the selected model.

```bash
python tools/train.py \
  --config configs/rocodet_flowri.json \
  --data-root data/RoCo-Bench \
  --resume work_dirs/rocodet_flowri/last.pt \
  --output work_dirs/rocodet_flowri
```

</details>

<a id="evaluation"></a>
## 📊 Evaluation

```bash
python tools/test.py \
  --config configs/rocodet_flowri.json \
  --checkpoint checkpoints/RoCoDet/FloW-RI/RoCoDet_FloW-RI_best_epoch_20261115.pt \
  --data-root data/RoCo-Bench \
  --device cuda:0 \
  --output work_dirs/rocodet_flowri_test
```

Use `--split validation` for validation or `--device cpu` for CPU evaluation. Run `python tools/test.py --help` for all options. Evaluation covers the complete selected split and saves `metrics.json`, per-modality predictions, ground truth and precision–recall curves. It does not select a new checkpoint.

### Verify Table 2

After the clean test above, compare the measured RGB, RDM and mean AP50 with the [reported values](tools/table2_expected.json):

```bash
python tools/verify_table2.py --model rocodet --dataset FloW-RI \
  --data-root data/RoCo-Bench --output work_dirs/rocodet_flowri_test
```

Use `rocodet` or the [baseline name](docs/experiments.md#independent-detectors-table-2) for `--model`. The checker validates test frame count and sample order, computes the mean before rounding and exits with a nonzero status if any score differs at two decimal places. It reads the existing `metrics.json`. Small numerical differences can occur across environments.

### Robustness evaluation

Add `--protocol corruption` to the test command for the 50 single-input degradation conditions in Table 1(a), or `--protocol spatial` for the 20 RGB spatial shifts in Table 1(b). Use a separate empty `--output` directory for each protocol. Both modes evaluate the full test split and include their own clean reference. Add `--level 1` for a shorter check.

Corruption changes one sensor at a time and preserves the original boxes. For spatial shifts, the RGB image and boxes move together while RDM inputs and annotations stay fixed. Boxes completely outside the original canvas are dropped and their frames are retained. Perturbations are deterministic for each sample and shared across checkpoints.

The output `robustness.json` reports AP50 for RGB and RDM, their equal-weight average, drops from clean in percentage points, and the mean across the evaluated conditions. Native-task baselines and supplementary diagnostics use the research archive's separate evaluation scripts.

## 📂 Repository layout

```text
configs/         Model and dataset configurations
rocodet/
  models/        Paired detectors and cooperation modules
  datasets/      Input loading and training augmentation
  engine/        Training loop, EMA and learning-rate schedule
  evaluation/    Native-coordinate COCO evaluation
tools/           Training, evaluation and inference entry points
examples/        A paired CARRADA inference example
figures/         Original paper figure PDFs and web previews
data/            Dataset placement, attribution and terms
checkpoints/     Checkpoint and training record index
docs/            Baseline setup and ablation commands
third_party/     Optional upstream detector checkouts
tests/           Protocol and evaluation regression tests
licenses/        Third-party code license
```

<a id="citation"></a>
## 📚 Citation


If you use RoCo-Bench in your research, please cite our paper and the three original dataset papers below. If you use only one component, please cite its original dataset paper alongside ours.

- **RoCoDet / RoCo-Bench:** arXiv link and BibTeX to be added.
- **CARRADA:** Ouaknine et al., *CARRADA Dataset: Camera and Automotive Radar with Range-Angle-Doppler Annotations*, ICPR 2020 (2021 proceedings).
- **FloW-RI:** Cheng et al., *FloW: A Dataset and Benchmark for Floating Waste Detection in Inland Waters*, ICCV 2021.
- **RADIal:** Rebut et al., *Raw High-Definition Radar for Multi-Task Learning*, CVPR 2022.

BibTeX entries and official sources are available in [SOURCES.md](data/SOURCES.md#references).

## 🤝 Acknowledgements and licenses

We thank the creators of CARRADA, FloW-RI and RADIal. Their contributions are documented in [dataset sources](data/SOURCES.md).

RT-DETRv2 implementation and COCO initialization come from [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR), licensed under [Apache 2.0](licenses/RT-DETR-APACHE-2.0.txt). Our decoder interface adapts its decoding flow. Our original software uses the [MIT license](LICENSE).

The [baseline guide](docs/experiments.md) credits the upstream detector projects. Upstream code and pretrained weights retain their respective terms.

Dataset assets, examples and embedded dataset imagery retain their original terms. The software MIT license does not cover those assets or automatically license paper figures. See [figure information](figures/README.md) before reuse.
