# Inference examples

One real CARRADA test pair is included, with native boxes and the original training normalization statistics. FloW-RI and RADIal examples are pending redistribution permission. These samples are for inference checks, not benchmark evaluation or training.

After installing the dependencies, downloading RT-DETR and placing the checkpoint, run:

```bash
python tools/inference.py --config configs/rocodet_carrada.json --checkpoint checkpoints/RoCoDet/CARRADA/RoCoDet_CARRADA_best_epoch_20261115.pt --data-root examples/RoCo-Bench --output work_dirs/example_carrada.json
```

For other datasets, obtain the corresponding data, configuration and checkpoint. The sample arrays and annotations retain the benchmark's native coordinates.

Inputs use `samples/<dataset>/<sequence_id>/rgb/` and `rdm/`, with paths supplied by `labels/<dataset>/test.jsonl`.

## Data attribution

Example samples retain the [upstream dataset terms](../data/SOURCES.md). Their inclusion does not grant redistribution rights; confirm permission for FloW-RI and RADIal before publishing these samples.
