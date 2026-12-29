# Checkpoints

Extract `checkpoints/` into the repository root. Each checkpoint contains both RGB and RDM branches.

| Bundle | Download | Access code |
| --- | --- | --- |
| checkpoints.zip (60 checkpoints and logs) | [Baidu Netdisk](https://pan.baidu.com/s/1PJzzGatFUzRm-QhQc0LuJQ?pwd=9fxe) | `9fxe` |

See [model options and dependencies](../docs/experiments.md) and [Verify Table 2](../README.md#verify-table-2).

## Main table

The bundle contains 36 Table 2 checkpoints and 24 Table 5 ablation checkpoints. Paths are relative to `checkpoints/`.

| Model | File |
| --- | --- |
| `RoCoDet`, `RT-DETRv2-R18` | `<model>/<dataset>/<model>_<dataset>_best_epoch_20261115.pt` |
| Other baselines | `<model>/<dataset>/<model>_<dataset>.pt` |

Use `FloW-RI`, `CARRADA` or `RADIal` for `<dataset>`. For example, `YOLOv8s/CARRADA/YOLOv8s_CARRADA.pt` uses `--baseline yolov8s` with `configs/rtdetrv2_carrada.json`.

## Component ablations (Table 5)

Use `ablations/<variant>/<dataset>/RoCoDet_<variant>_<dataset>.pt` with the matching `--ablation` option. The full model uses the Table 2 checkpoint.

```bash
python tools/test.py --config configs/rocodet_flowri.json --ablation no-tmr \
  --checkpoint checkpoints/ablations/no-tmr/FloW-RI/RoCoDet_no-tmr_FloW-RI.pt \
  --data-root data/RoCo-Bench --output work_dirs/no_tmr_flowri
```

## Records

Each folder includes the selected epoch and test AP50 in `train.log` (35 complete, 13 partial) or `evaluation.log` (12 evaluation summaries). Training logs list the available epoch and update counts. Test summaries use percentages and epoch records use fractions.
