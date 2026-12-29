# Checkpoints and logs

Extract the bundle into the repository root. Paths below are relative to `checkpoints/`. Keep the model and dataset directories intact. Each checkpoint contains both branches.

| Bundle | Download | Access code |
| --- | --- | --- |
| RoCoDet and RT-DETRv2 (6 checkpoints) | [Baidu Netdisk](https://pan.baidu.com/s/1edCvtbGIrHr0KjsQQ_IUzg) | `vecg` |
| Main table and ablation records | Pending upload | — |

See the [experiment guide](../docs/experiments.md) for the matching model options, dependencies and training commands.

## Main table

The expanded bundle has 35 complete training logs, 13 partial training logs and 12 evaluation summaries across the main table and ablations. See [Verify Table 2](../README.md#verify-table-2) to compare a clean test run with the paper.

The 36 validation-selected checkpoints cover 12 models on three datasets. Each cell gives test Avg AP50 (%) and record coverage. Scores are transcribed from the paper. The two modality scores appear in the adjacent record.

- **Complete** — the recorded epoch and optimizer update indices cover the training budget.
- **Partial** — some epoch or update records are unavailable. See the counts in `train.log`.
- **Evaluation only** — `evaluation.log` contains the selected checkpoint and recorded scores. The training trace was unavailable.

| Model | FloW-RI | CARRADA | RADIal |
| --- | --- | --- | --- |
| `RT-DETRv2-R18` | 63.07 · complete | 70.84 · complete | 87.16 · partial |
| `YOLOv5s` | 67.02 · complete | 71.36 · complete | 86.10 · evaluation only |
| `YOLOv8s` | 64.22 · evaluation only | 71.99 · complete | 86.59 · evaluation only |
| `Faster-R-CNN` | 68.37 · complete | 70.70 · complete | 87.68 · complete |
| `Cascade-R-CNN` | 38.94 · evaluation only | 69.60 · partial | 79.17 · evaluation only |
| `FCOS` | 54.49 · evaluation only | 67.25 · partial | 80.40 · evaluation only |
| `Deformable-DETR` | 67.25 · evaluation only | 72.79 · complete | 86.33 · complete |
| `RetinaNet` | 63.59 · evaluation only | 71.38 · complete | 81.98 · evaluation only |
| `YOLOX-S` | 71.59 · complete | 74.82 · partial | 87.54 · partial |
| `YOLOv10-S` | 61.62 · evaluation only | 72.60 · complete | 86.63 · complete |
| `YOLOv9-S` | 65.22 · evaluation only | 71.41 · complete | 87.10 · partial |
| `RoCoDet` | 76.51 · complete | 76.40 · complete | 88.30 · complete |

### Paths

- RoCoDet and RT-DETRv2-R18 use `<model>/<dataset>/<model>_<dataset>_best_epoch_20261115.pt`.
- Other detectors use `<model>/<dataset>/<model>_<dataset>.pt`, e.g. `YOLOv8s/CARRADA/YOLOv8s_CARRADA.pt`.
- Each model directory contains one record per dataset next to its checkpoint.

## Ablation logs

The eight additional component configurations have 24 records at `ablations/<variant>/<dataset>/train.log`. The full model is listed above. Ablation checkpoints can be produced by training the corresponding configuration.

| Ablation | FloW-RI | CARRADA | RADIal |
| --- | --- | --- | --- |
| `tmr-only` | 70.63 · complete | 71.05 · complete | 86.91 · partial |
| `rcqi-tmr` | 70.92 · complete | 74.00 · complete | 86.97 · partial |
| `oqc-tmr` | 71.28 · complete | 71.32 · complete | 87.65 · partial |
| `oqc-rcqi-tmr` | 71.61 · complete | 74.42 · partial | 87.86 · partial |
| `spm-tmr` | 71.51 · complete | 71.96 · complete | 87.39 · complete |
| `spm-rcqi-tmr` | 71.73 · complete | 75.67 · partial | 87.72 · complete |
| `spm-oqc-tmr` | 71.90 · complete | 72.20 · complete | 87.73 · partial |
| `no-tmr` | 65.57 · complete | 74.64 · complete | 87.48 · complete |

The logs summarize available archived measurements. They give coverage counts and use percentages for the test summary and fractions for AP in epoch records.
