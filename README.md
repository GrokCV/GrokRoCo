<div align="center">

# GrokRoCo
### Towards Projection-Free Radar–Optical Co-Detection

**RoCoDet · RoCo-Bench · Native RGB & RDM Detection**

Xuanze Jiang · Changhao Wang · Boyang Li · Weidong Sheng · Kehua Guo · Yimian Dai

[![Code license](https://img.shields.io/badge/Code-MIT-16806A)](LICENSE)

[🚀 Quick start](#quick-start) · [🧭 Overview](#overview) · [🏗️ Architecture](#architecture) · [🗂️ RoCo-Bench](#benchmark) · [🧪 Experiments](docs/experiments.md) · [📚 Citation](#citation)

</div>

<a id="overview"></a>
## 🧭 Overview

RoCoDet exchanges object queries between RGB and range-Doppler (RDM) detectors. Each branch predicts boxes in its own coordinates. [RoCo-Bench](#benchmark) provides 16,628 synchronized pairs across three datasets.

<a id="quick-start"></a>
## 🚀 Quick start

### 1. Install

Tested on Linux with Python 3.10, PyTorch 2.1.2, torchvision 0.16.2 and NumPy 1.26.4.

```bash
conda create -n rocodet python=3.10 -y
conda activate rocodet
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.4
```

For CPU inference, replace `cu121` with `cpu`.

```bash
git clone https://github.com/GrokCV/GrokRoCo.git
cd GrokRoCo
python -m pip install -e .
```

Install the [RT-DETRv2 source](https://github.com/lyuwenyu/RT-DETR) at the tested revision.

```bash
git clone https://github.com/lyuwenyu/RT-DETR.git third_party/RT-DETR
git -C third_party/RT-DETR checkout 29320b6
```

For a custom installation, set `ROCODET_REFERENCE_ROOT` to the `rtdetrv2_pytorch` directory containing `src/`.

### 2. Download

| Archive | Download | Access code | Extract to |
| --- | --- | --- | --- |
| RoCo-Bench.zip | [Baidu Netdisk](https://pan.baidu.com/s/152kRt-2QipTh5MPFQcnn8w?pwd=3gny) | `3gny` | `data/` |
| checkpoints.zip (60 checkpoints and logs) | [Baidu Netdisk](https://pan.baidu.com/s/1PJzzGatFUzRm-QhQc0LuJQ?pwd=9fxe) | `9fxe` | Repository root |

Extract to [data/RoCo-Bench/](data/README.md) and [checkpoints/](checkpoints/README.md). See [dataset sources and terms](data/SOURCES.md) for attribution and redistribution status.

### 3. Predict one pair

Use the [included CARRADA example](examples/README.md) with the RoCoDet CARRADA checkpoint.

```bash
python tools/inference.py \
  --config configs/rocodet_carrada.json \
  --checkpoint checkpoints/RoCoDet/CARRADA/RoCoDet_CARRADA_best_epoch_20261115.pt \
  --data-root examples/RoCo-Bench \
  --device cpu \
  --output work_dirs/example_carrada.json
```

The output contains RGB and RDM detections. Each `bbox` is `[x, y, width, height]` in native pixels. Category IDs start at 1 within each dataset.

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

Use a fresh output directory for each run. The evaluator saves metrics, predictions, labels and precision–recall curves. Use `--split validation` for validation or `--device cpu` for CPU inference.

### Verify Table 2

Compare the full test results with the [reported AP50 values](tools/table2_expected.json).

```bash
python tools/verify_table2.py --model rocodet --dataset FloW-RI \
  --data-root data/RoCo-Bench --output work_dirs/rocodet_flowri_test
```

The checker verifies sample order and compares RGB, RDM and their mean at two decimal places. It computes the mean before rounding.

### Complexity and throughput (Table 3)

```bash
python tools/benchmark.py --config configs/rocodet_carrada.json \
  --checkpoint checkpoints/RoCoDet/CARRADA/RoCoDet_CARRADA_best_epoch_20261115.pt \
  --device cuda:0 --output work_dirs/rocodet_benchmark.json
```

The script reports parameters, core GFLOPs, mean latency and RGB–RDM pairs per second. It uses synthetic inputs and the same `--baseline` and `--ablation` options as evaluation. See [timing protocol and model differences](docs/experiments.md#benchmarking-table-3).

### Robustness (Table 4)

| Option | Test conditions |
| --- | --- |
| `--protocol corruption` | 50 single-modality degradations |
| `--protocol spatial` | 20 RGB transforms with matching box updates |

Append one option to the test command. Each run saves the clean reference, per-condition AP50, mean AP50 and drops in percentage points to `robustness.json`. Use `--level 1` for a short check.

## 🧪 Paper experiments

| Experiment | Run option | Guide |
| --- | --- | --- |
| RoCoDet | `--config configs/rocodet_carrada.json` | [Quick start](#quick-start) |
| Independent detectors | `--baseline`, e.g. `faster_rcnn` | [All 11 baselines](docs/experiments.md#independent-detectors-table-2) |
| Component ablations | `--ablation`, e.g. `no-tmr` | [All 8 variants](docs/experiments.md#component-ablations-table-5) |

## 🏋️ Training

For RoCoDet, its ablations and RT-DETRv2, download the [R18-vd COCO initializer](https://github.com/lyuwenyu/RT-DETR/tree/29320b6/rtdetrv2_pytorch) to `checkpoints/pretrained/`.

```bash
python tools/train.py \
  --config configs/rocodet_flowri.json \
  --data-root data/RoCo-Bench \
  --coco-checkpoint checkpoints/pretrained/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth \
  --output work_dirs/rocodet_flowri
```

The trainer writes `updates.jsonl` and `epochs.jsonl`. It selects the EMA checkpoint with the highest mean validation AP50, keeping the earliest tie.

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

<a id="benchmark"></a>
## 🗂️ RoCo-Bench

<p align="center">
  <a href="figures/benchmark.pdf"><img src="figures/benchmark.png" alt="RoCo-Bench paired samples; open the PDF for full detail" width="600"></a>
</p>

[📄 Original dataset figure PDF](figures/benchmark.pdf)

FloW-RI, CARRADA and RADIal, top to bottom. Radar intensity is scaled for display.

| Dataset | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| CARRADA | 3,527 | 765 | 738 | 5,030 |
| FloW-RI | 2,339 | 533 | 557 | 3,429 |
| RADIal | 6,162 | 984 | 1,023 | 8,169 |

<a id="citation"></a>
## 📚 Citation

Please cite *Towards Projection-Free Radar–Optical Co-Detection* and the datasets you use. [Dataset BibTeX](data/SOURCES.md#references)

- **CARRADA:** Ouaknine et al., *CARRADA Dataset: Camera and Automotive Radar with Range-Angle-Doppler Annotations*, ICPR 2020 (2021 proceedings).
- **FloW-RI:** Cheng et al., *FloW: A Dataset and Benchmark for Floating Waste Detection in Inland Waters*, ICCV 2021.
- **RADIal:** Rebut et al., *Raw High-Definition Radar for Multi-Task Learning*, CVPR 2022.

## 🤝 Acknowledgements and licenses

GrokRoCo code is licensed under [MIT](LICENSE). The decoder adapts [RT-DETRv2](https://github.com/lyuwenyu/RT-DETR) under [Apache 2.0](licenses/RT-DETR-APACHE-2.0.txt). See the [baseline guide](docs/experiments.md), [dataset terms](data/SOURCES.md) and [figure credits](figures/README.md) for third-party sources and licenses.
