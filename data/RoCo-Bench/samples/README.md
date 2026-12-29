# Samples

Extract the dataset with this layout:

```text
samples/<dataset>/<sequence_id>/
  rgb/<sample>_rgb.jpg
  rdm/<sample>_rdm.npy
```

Dataset names are `CARRADA`, `FloW-RI` and `RADIal`. Keep the original sequence names and supplied sample filenames. Annotation paths are relative to the RoCo-Bench root. The loader reads these paths and applies preprocessing.

See the [CARRADA example](../../../examples/README.md) for a sample pair.
