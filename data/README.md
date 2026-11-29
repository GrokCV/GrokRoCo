# Data


| Archive | Download | Access code |
| --- | --- | --- |
| RoCo-Bench.zip | [Baidu Netdisk](https://pan.baidu.com/s/16C46VuurpKhpvMteIhplYw) | `6nkq` |

Extract it into `data/` from the repository root. The archive already contains the `RoCo-Bench/` folder.

```text
data/RoCo-Bench/
  samples/<dataset>/<sequence_id>/
    rgb/
    rdm/
  labels/<dataset>/
    train.jsonl
    val.jsonl
    test.jsonl
    statistics.json
```

Each JSONL row identifies one synchronized RGB/RDM pair and provides boxes in both native coordinate systems. The loader resizes RGB to 640 by 640 and normalizes native RDM values with training statistics. RDM is repeated over three channels inside the detector.

Each row contains sample_id, image_id, dataset_id, sequence_id, split, camera_path, rd_path, rgb and rdm. Each modality supplies native_size_wh, boxes_xyxy, labels and supervision. Input paths are relative to the data root. RDM supports .npy or .mat with the RDM1 field. statistics.json stores training-only RDM mean and standard deviation.

Class IDs are pedestrian=0, cyclist=1, CARRADA car=2, RADIal vehicle=3 and FloW-RI waste=4. Dataset configurations select the active classes.

| Component | Original source | Terms |
| --- | --- | --- |
| CARRADA | [Official dataset](https://arthurouaknine.github.io/codeanddata/carrada) | CC BY-NC-SA 4.0 applies. |
| FloW-RI | [Official access instructions](https://github.com/ORCAUBOAT/FloW-Dataset) | Redistribution terms or permission pending. |
| RADIal | [Official dataset](https://github.com/valeoai/RADIal) | Redistribution terms or permission pending. |

Official source downloads require RoCo-Bench preparation and are not drop-in replacements for this layout. See [SOURCES.md](SOURCES.md) before redistributing data or examples.

Use --data-root data/RoCo-Bench. Alternative locations are supported through --data-root.

See [samples](RoCo-Bench/samples/README.md) and [labels](RoCo-Bench/labels/README.md) for placement details.

Samples are grouped by original sequence ID, with separate `rgb/` and `rdm/` directories. Annotations include `sequence_id`; `camera_path` and `rd_path` are relative to the data root. The loader follows these paths. Split membership is defined only by the JSONL files.

## Sources and usage terms

See [SOURCES.md](SOURCES.md) for original authors, citations, modifications and dataset-specific terms. Public redistribution of the FloW-RI and RADIal components remains pending permission or verified terms.

Planned data license: **CC BY-NC-SA 4.0**, subject to the component-specific permissions described in [SOURCES.md](SOURCES.md).

## Citation

If you use RoCo-Bench in your research, please cite our paper and the three original dataset papers below. If you use only one component, please cite its original dataset paper alongside ours.

- **RoCoDet / RoCo-Bench:** arXiv link and BibTeX to be added.
- **CARRADA:** Ouaknine et al., *CARRADA Dataset: Camera and Automotive Radar with Range-Angle-Doppler Annotations*, ICPR 2020 (2021 proceedings).
- **FloW-RI:** Cheng et al., *FloW: A Dataset and Benchmark for Floating Waste Detection in Inland Waters*, ICCV 2021.
- **RADIal:** Rebut et al., *Raw High-Definition Radar for Multi-Task Learning*, CVPR 2022.

BibTeX entries and official sources are available in [SOURCES.md](SOURCES.md#references).
