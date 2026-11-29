# Checkpoints


Download links will be added here. Keep the model and dataset subdirectories when extracting the checkpoint bundle. All paths below are relative to checkpoints/.

| Model | Dataset | Configuration | Checkpoint |
| --- | --- | --- | --- |
| RoCoDet | CARRADA | [rocodet_carrada.json](../configs/rocodet_carrada.json) | RoCoDet/CARRADA/RoCoDet_CARRADA_best_epoch_20261115.pt |
| RoCoDet | FloW-RI | [rocodet_flowri.json](../configs/rocodet_flowri.json) | RoCoDet/FloW-RI/RoCoDet_FloW-RI_best_epoch_20261115.pt |
| RoCoDet | RADIal | [rocodet_radial.json](../configs/rocodet_radial.json) | RoCoDet/RADIal/RoCoDet_RADIal_best_epoch_20261115.pt |
| RT-DETRv2 | CARRADA | [rtdetrv2_carrada.json](../configs/rtdetrv2_carrada.json) | RT-DETRv2-R18/CARRADA/RT-DETRv2-R18_CARRADA_best_epoch_20261115.pt |
| RT-DETRv2 | FloW-RI | [rtdetrv2_flowri.json](../configs/rtdetrv2_flowri.json) | RT-DETRv2-R18/FloW-RI/RT-DETRv2-R18_FloW-RI_best_epoch_20261115.pt |
| RT-DETRv2 | RADIal | [rtdetrv2_radial.json](../configs/rtdetrv2_radial.json) | RT-DETRv2-R18/RADIal/RT-DETRv2-R18_RADIal_best_epoch_20261115.pt |

## COCO initialization

For training, download rtdetrv2_r18vd_120e_coco_rerun_48.1.pth from the [official model links](https://github.com/lyuwenyu/RT-DETR/tree/29320b6/rtdetrv2_pytorch). Place it at:

    checkpoints/pretrained/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth

Pass this path to --coco-checkpoint. Published RoCoDet and baseline checkpoints are loaded with --checkpoint for evaluation and inference.

## Layout

    checkpoints/
      README.md
      RoCoDet/
        CARRADA/
        FloW-RI/
        RADIal/
      RT-DETRv2-R18/
        CARRADA/
        FloW-RI/
        RADIal/
      pretrained/

Weight files are excluded from Git.

## Training records

Training records are delivered in the cloud checkpoint bundle, not committed to this repository. Each model/dataset directory contains its checkpoint and a `training/` directory:

```text
training/
  train.log
  config.json
  metrics.jsonl
  README.md
  original/
```

`train.log` consolidates the retained original configuration, environment, initialization, training/validation events and final records. `metrics.jsonl` retains all recorded metric fields; `original/` preserves the source artifacts. These are archival compilations, not new training runs. Coverage and missing periods are documented in each training README and the log's archive-coverage section.
