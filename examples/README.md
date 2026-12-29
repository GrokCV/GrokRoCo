# CARRADA example

Run the included RGB/RDM pair from the repository root after [installation](../README.md#quick-start).

```bash
python tools/inference.py \
  --config configs/rocodet_carrada.json \
  --checkpoint checkpoints/RoCoDet/CARRADA/RoCoDet_CARRADA_best_epoch_20261115.pt \
  --data-root examples/RoCo-Bench \
  --device cpu \
  --output work_dirs/example_carrada.json
```

Use the full [RoCo-Bench dataset](../data/README.md) for benchmark scores. The example includes CARRADA data and adapted annotations under [CC BY-NC-SA 4.0](../data/SOURCES.md).
