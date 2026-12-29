# Main detectors and component ablations

Use the [quick start](../README.md#quick-start) for RoCo-Bench, PyTorch and RT-DETRv2. The same training, inference and evaluation commands support all three datasets. Select the dataset with the configuration suffix `flowri`, `carrada` or `radial`. See the [checkpoint paths](../checkpoints/README.md).

## Independent detectors (Table 2)

Each baseline trains two independent copies of the detector. RGB is resized to 640 × 640. For the additional detectors, the standardized RDM is repeated across three channels. The adapters preserve aspect ratio when resizing its long edge to 640. Faster R-CNN performs that resize internally. RT-DETRv2 reads the native RDM grid. All predictions are mapped back to each sensor's own coordinates.

| Detector | `--baseline` | Implementation and training initialization |
| --- | --- | --- |
| RT-DETRv2-R18 | `rtdetrv2` | [RT-DETRv2](https://github.com/lyuwenyu/RT-DETR/tree/29320b6/rtdetrv2_pytorch), R18-vd COCO |
| YOLOv5s | `yolov5s` | [YOLOv5 v7.0](../third_party/yolov5), yolov5s.pt |
| YOLOv8s | `yolov8s` | [Ultralytics](https://github.com/ultralytics/ultralytics/tree/v8.3.0), yolov8s.pt |
| Faster R-CNN | `faster_rcnn` | [Torchvision Faster R-CNN FPN v2](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth), adapted R18-vd |
| Cascade R-CNN | `cascade_rcnn` | [MMDetection Cascade R-CNN](https://github.com/open-mmlab/mmdetection/tree/v3.3.0/configs/cascade_rcnn), R50 FPN 1× COCO, adapted R18-vd |
| FCOS | `fcos` | [MMDetection FCOS](https://github.com/open-mmlab/mmdetection/tree/v3.3.0/configs/fcos), R50 Caffe FPN GN-head 1× COCO, adapted R18-vd |
| Deformable DETR | `deformable_detr` | [MMDetection Deformable DETR](https://github.com/open-mmlab/mmdetection/tree/v3.3.0/configs/deformable_detr), R50 50-epoch COCO, adapted R18-vd, 50 queries |
| RetinaNet | `retinanet` | [MMDetection RetinaNet](https://github.com/open-mmlab/mmdetection/tree/v3.3.0/configs/retinanet), standard R18 FPN 1× COCO |
| YOLOX-S | `yolox_s` | [YOLOX](../third_party/yolox), yolox_s.pth |
| YOLOv10-S | `yolov10_s` | [YOLOv10](../third_party/yolov10), yolov10s.pt |
| YOLOv9-S | `yolov9_s` | [YOLOv9](../third_party/yolov9), yolov9-s.pt with dual detection heads |

### Optional dependencies

Run commands from the repository root. Use a separate environment per YOLO family where packages share import names. Git submodules pin the source used by the adapters. Each upstream project retains its own license. For example, to use YOLOv5s on Linux:

```bash
git submodule update --init third_party/yolov5
python -m pip install "setuptools<81" "ipython<9" "pandas<3" seaborn requests psutil thop tqdm GitPython "opencv-python<4.12"
export PYTHONPATH="$PWD/third_party/yolov5:${PYTHONPATH:-}"
```

For YOLOv9-S use the same commands with `yolov9` in both paths. For YOLOX-S or YOLOv10-S, initialize `third_party/yolox` or `third_party/yolov10` and set the corresponding path in the same way. YOLOX-S uses `loguru tabulate thop psutil opencv-python`. YOLOv10-S uses the THU-MIG implementation of `ultralytics` and requires `huggingface-hub requests psutil py-cpuinfo pandas seaborn tqdm opencv-python`. For YOLOv8s install `ultralytics==8.3.0` in its own environment. Keep NumPy below 2 and OpenCV below 4.12 with the quick-start environment.

Faster R-CNN uses the quick-start Torchvision installation. For the four MMDetection models, use PyTorch 2.1.2, Torchvision 0.16.2 and a compatible build of MMCV with compiled operators. For the CUDA 12.1 environment:

```bash
python -m pip install mmengine==0.10.7
python -m pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html
python -m pip install mmdet==3.3.0 "opencv-python<4.12" "numpy<2"
```

### Evaluate or train

For evaluation, use the released paired checkpoint. For example:

```bash
python tools/test.py --config configs/rtdetrv2_carrada.json --baseline faster_rcnn \
  --checkpoint checkpoints/Faster-R-CNN/CARRADA/Faster-R-CNN_CARRADA.pt \
  --data-root data/RoCo-Bench --output work_dirs/faster_carrada_test
```

For a single example, replace `tools/test.py` with `tools/inference.py`, use `--data-root examples/RoCo-Bench` and supply a JSON output filename. For the full robustness protocols, see [evaluation](../README.md#evaluation).

For fresh training, pass the detector's official COCO initializer as `--coco-checkpoint`. The four adapted R18-vd models also require `--backbone-checkpoint`. They replace the original backbone with RT-DETRv2's PResNet-18 and reuse shape-compatible detector weights. Task-specific output layers are reinitialized where necessary. Example:

```bash
python tools/train.py --config configs/rtdetrv2_carrada.json --baseline faster_rcnn \
  --coco-checkpoint checkpoints/pretrained/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth \
  --backbone-checkpoint checkpoints/pretrained/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth \
  --data-root data/RoCo-Bench --output work_dirs/faster_carrada
```

Use the same detector option for training, resuming and testing. [Adapter code](../rocodet/models/baselines)

## Benchmarking (Table 3)

Use the [benchmark command](../README.md#complexity-and-throughput-table-3) with a CARRADA checkpoint. For RT-DETRv2, use `configs/rtdetrv2_carrada.json` and its checkpoint. Add the matching `--baseline` for other detectors. The script accepts `--device cpu` for a quick check.

- **Parameters** count all registered parameters once, including frozen layers.
- **Core GFLOPs** sum PyTorch profiler counts for `conv2d`, `mm`, `bmm`, `addmm` and `matmul` at two FLOPs per multiply–accumulate.
- **FPS** is the reciprocal of mean latency per pair. Each call includes decoding, applicable NMS and result conversion. Inputs are already in memory.

Table 3 used one RTX 3090, FP32, TF32 disabled, and a fixed synthetic pair (RGB 1 × 3 × 640 × 640, RDM 1 × 1 × 512 × 256). Defaults are `--warmup 20 --repeats 100` with CUDA synchronization around each timed call. The profiler runs separately. Throughput depends on the hardware and runtime.

The script measures the loaded implementation. Table 3 used earlier dual-branch wrappers for YOLOv5s and YOLOv8s. The released RoCoDet omits an unused frozen linear layer and skips redundant projections of the local token.

| CARRADA model | Table 3 params (M) | Released params (M) | Table 3 / released core GFLOPs |
| --- | ---: | ---: | ---: |
| YOLOv5s | 16.96 | 14.06 | 23.66 / 23.66 |
| YOLOv8s | 22.59 | 19.68 | 35.02 / 35.02 |
| RoCoDet | 42.27 | 42.14 | 78.20 / 78.19 |

## Component ablations (Table 5)

Use a RoCoDet configuration and select one row with `--ablation`. Omit this option for the full model. The module sets are defined in [variants.py](../rocodet/variants.py).

| Option | SPM | OQC | RCQI | TMR |
| --- | :---: | :---: | :---: | :---: |
| `tmr-only` | – | – | – | ✓ |
| `rcqi-tmr` | – | – | ✓ | ✓ |
| `oqc-tmr` | – | ✓ | – | ✓ |
| `oqc-rcqi-tmr` | – | ✓ | ✓ | ✓ |
| `spm-tmr` | ✓ | – | – | ✓ |
| `spm-rcqi-tmr` | ✓ | – | ✓ | ✓ |
| `spm-oqc-tmr` | ✓ | ✓ | – | ✓ |
| `no-tmr` | ✓ | ✓ | ✓ | – |
| Full RoCoDet | ✓ | ✓ | ✓ | ✓ |

SPM controls count and position–area supervision. OQC supplies query centers to RCQI. With RCQI disabled, queries pass through unchanged and enabled auxiliary heads keep their losses. OQC has no separate loss. With TMR disabled, cross-modal messages have unit reliability.

```bash
python tools/train.py --config configs/rocodet_carrada.json --ablation no-tmr \
  --coco-checkpoint checkpoints/pretrained/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth \
  --data-root data/RoCo-Bench --output work_dirs/no_tmr_carrada

python tools/test.py --config configs/rocodet_carrada.json --ablation no-tmr \
  --checkpoint checkpoints/ablations/no-tmr/CARRADA/RoCoDet_no-tmr_CARRADA.pt --data-root data/RoCo-Bench \
  --output work_dirs/no_tmr_carrada_test
```

For your own run, replace the [released checkpoint](../checkpoints/README.md#component-ablations-table-5) with `work_dirs/no_tmr_carrada/best.pt`. Scores refer to individual runs.
