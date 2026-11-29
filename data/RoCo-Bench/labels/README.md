# Labels

Each dataset directory (`CARRADA`, `FloW-RI`, `RADIal`) contains:

```text
train.jsonl
val.jsonl
test.jsonl
statistics.json
```

Each JSONL row describes one paired sample, including native RGB/RDM boxes and class IDs. `statistics.json` provides training-only RDM normalization statistics. Use the supplied annotations and splits without regenerating them.

See [the data guide](../../README.md) for the annotation fields and class mapping. Annotation files are excluded from Git.
