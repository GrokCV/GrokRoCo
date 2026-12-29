# RoCo-Bench

| Archive | Download | Access code |
| --- | --- | --- |
| RoCo-Bench.zip | [Baidu Netdisk](https://pan.baidu.com/s/152kRt-2QipTh5MPFQcnn8w?pwd=3gny) | `3gny` |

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

Use `--data-root data/RoCo-Bench`. Each JSONL row pairs a camera image and an RDM through the relative paths `camera_path` and `rd_path`. The split files define sample membership. Boxes use native pixel coordinates `[x_min, y_min, x_max, y_max]`.

| Dataset | Class IDs in the annotations |
| --- | --- |
| CARRADA | 0 pedestrian, 1 cyclist, 2 car |
| RADIal | 3 vehicle |
| FloW-RI | 4 waste |

The loader resizes RGB inputs to 640 × 640 and standardizes RDMs with the supplied training statistics.

[Samples](RoCo-Bench/samples/README.md) · [Labels](RoCo-Bench/labels/README.md) · [Attribution, licenses and BibTeX](SOURCES.md)
