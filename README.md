# GrokRoCo

PyTorch implementation of **RoCoDet** for projection-free RGB–range-Doppler co-detection.

RoCoDet predicts boxes in each modality's native coordinates. Scene-Prior Mining (SPM) estimates local position–area distributions and class counts. Object-query centers (OQC), receiver-conditioned query interaction (RCQI), and input-quality prediction (TMR) support cross-modal cooperation.

Two models are available:

| Configuration prefix | Model |
| --- | --- |
| rocodet | RoCoDet with SPM and reliability-guided query cooperation |
| rtdetrv2 | Two independent RT-DETRv2-R18 branches |

## Installation

Use Python 3.10 or 3.11. Install PyTorch and torchvision for your CPU or CUDA environment, then install this project:

    python -m pip install -e .

Download the official RT-DETR implementation:

    git clone https://github.com/lyuwenyu/RT-DETR.git third_party/RT-DETR
    git -C third_party/RT-DETR checkout 29320b6

The expected decoder file is:

    third_party/RT-DETR/rtdetrv2_pytorch/src/zoo/rtdetr/rtdetrv2_decoder.py

Our package declares the runtime dependencies needed to import the upstream model. An alternative checkout location can be supplied through --reference-root or ROCODET_REFERENCE_ROOT. Point it to rtdetrv2_pytorch, which contains src/.

## Data and checkpoints

RoCo-Bench is planned for release under CC BY-NC-SA 4.0, subject to upstream permissions and any component-specific terms.

Follow [data/README.md](data/README.md) to place RoCo-Bench under data/.
Follow [checkpoints/README.md](checkpoints/README.md) to download model weights and COCO initialization.

| Component | Original source | RoCo-Bench download |
| --- | --- | --- |
| CARRADA | [Official dataset](https://arthurouaknine.github.io/codeanddata/carrada) | Link pending; CC BY-NC-SA 4.0 applies. |
| FloW-RI | [Official access instructions](https://github.com/ORCAUBOAT/FloW-Dataset) | Redistribution terms or permission pending. |
| RADIal | [Official dataset](https://github.com/valeoai/RADIal) | Redistribution terms or permission pending. |

Original source links are not preprocessed RoCo-Bench downloads. Dataset assets and examples have separate terms from the software license; see [sources, citations and permissions](data/SOURCES.md).


## Train

Download rtdetrv2_r18vd_120e_coco_rerun_48.1.pth from the official RT-DETR model links. It initializes the two independent branches.

    python tools/train.py --config configs/rocodet_flowri.json --data-root data/RoCo-Bench --coco-checkpoint checkpoints/pretrained/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth --output work_dirs/rocodet_flowri

For the baseline, use configs/rtdetrv2_flowri.json. Both models use the same paired-data interface, trainer and evaluator. The other supplied dataset configurations are carrada and radial.

Each new training run generates a random seed and records it in config.json and the checkpoints. Resume restores the saved seed and random states.

Training uses FP32, AdamW, gradient clipping, EMA, linear warmup, a learning-rate plateau and final cosine decay. Training pairs are shuffled without replacement and the final short batch is retained. RGB flipping and single-modality synthetic degradation are applied during training.

Each epoch records training loss, validation loss and native RGB/RDM COCO metrics. The best EMA checkpoint is selected by the mean validation AP50, with earliest ties retained.

Training saves best.pt and last.pt. The latter includes the model, EMA, optimizer and random states for epoch-boundary resume:


    python tools/train.py --config configs/rocodet_flowri.json --data-root data/RoCo-Bench --resume work_dirs/rocodet_flowri/last.pt --output work_dirs/rocodet_flowri

## Evaluate

    python tools/test.py --config configs/rocodet_flowri.json --checkpoint checkpoints/RoCoDet/FloW-RI/RoCoDet_FloW-RI_best_epoch_20261115.pt --data-root data/RoCo-Bench --output work_dirs/rocodet_flowri_test

Use --device cpu for CPU evaluation or --device cuda:0 for a GPU. The output includes metrics.json, per-modality predictions, ground truth and precision–recall curves. Evaluation always uses the complete selected split and never chooses a new checkpoint.

## Predict one pair

A real CARRADA pair is included in [examples/](examples/README.md). FloW-RI and RADIal examples are pending redistribution permission. Use `--data-root examples/RoCo-Bench` to try inference without downloading the full dataset.

    python tools/inference.py --config configs/rocodet_flowri.json --checkpoint checkpoints/RoCoDet/FloW-RI/RoCoDet_FloW-RI_best_epoch_20261115.pt --data-root data/RoCo-Bench --sample-index 0 --output work_dirs/prediction.json

The output contains RGB and RDM boxes in their original image coordinates.

## Repository layout

    checkpoints/             Downloaded weights and placement instructions
    data/                    Dataset and placement instructions
    configs/                 Dataset and model configurations
    rocodet/
      models/
        detector.py          Paired detector
        rtdetr.py            Official RT-DETRv2 integration
        decoder.py           First-layer query interface
        interaction/
          scene_prior.py     SPM
          query_centers.py   OQC
          cooperation.py     RCQI and reliability-guided cooperation
          reliability.py     TMR
      datasets/              Paired samples and training augmentation
      engine/                Training, EMA and learning-rate schedule
      evaluation/            Native-coordinate COCO evaluation
    tools/                   Train, test and inference commands
    tests/                   Protocol and gradient regression tests
    licenses/                Third-party license

## Attribution

RT-DETRv2 implementation and COCO initialization come from [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR), licensed under [Apache 2.0](licenses/RT-DETR-APACHE-2.0.txt). Our decoder interface adapts its decoding flow. The remaining project code uses the [MIT license](LICENSE).

Dataset assets and examples are governed separately by their [original sources and terms](data/SOURCES.md); the software MIT license does not cover them.

## Citation

If you use RoCo-Bench in your research, please cite our paper and the three original dataset papers below. If you use only one component, please cite its original dataset paper alongside ours.

- **RoCoDet / RoCo-Bench:** arXiv link and BibTeX to be added.
- **CARRADA:** Ouaknine et al., *CARRADA Dataset: Camera and Automotive Radar with Range-Angle-Doppler Annotations*, ICPR 2020 (2021 proceedings).
- **FloW-RI:** Cheng et al., *FloW: A Dataset and Benchmark for Floating Waste Detection in Inland Waters*, ICCV 2021.
- **RADIal:** Rebut et al., *Raw High-Definition Radar for Multi-Task Learning*, CVPR 2022.

BibTeX entries and official sources are available in [SOURCES.md](data/SOURCES.md#references).
