# Checkpoints


| Archive | Download | Access code |
| --- | --- | --- |
| checkpoints.zip | [Baidu Netdisk](https://pan.baidu.com/s/1edCvtbGIrHr0KjsQQ_IUzg) | `vecg` |

Extract it into the repository root. The archive already contains `checkpoints/`; do not extract it into a second `checkpoints/` folder. Keep the model and dataset subdirectories. All paths below are relative to `checkpoints/`.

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

Cloud downloads pair each checkpoint with one `train.log` in the same model/dataset directory. The log includes recorded configuration, environment, initialization, training/validation summaries and available final metrics. It is formatted from original records, not produced by a new training run. Coverage notes appear at the end.

Raw artifacts are retained in the complete research archive. Training logs are not committed to GitHub.
