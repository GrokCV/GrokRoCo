"""Compare a GrokRoCo tools/test.py output to the paper's Table 2."""

import argparse
import json
from pathlib import Path

EXPECTED = json.loads(Path(__file__).with_name("table2_expected.json").read_text(encoding="utf-8"))


def check(model, dataset, data_root, output):
    path = Path(output) / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    annotation = Path(data_root) / "labels" / dataset / "test.jsonl"
    with annotation.open(encoding="utf-8") as handle:
        ids = [json.loads(line)["sample_id"] for line in handle if line.strip()]
    size = {"FloW-RI": 557, "CARRADA": 738, "RADIal": 1023}[dataset]
    if (
        len(ids) != size
        or len(set(ids)) != size
        or metrics["frames"] != size
        or ids != metrics["sample_ids"]
    ):
        raise ValueError("The ordered test split differs from the benchmark")
    scores = [metrics["metrics"][side]["AP50"] * 100 for side in ("rgb", "rdm")]
    if any(not 0 <= score <= 100 for score in scores):
        raise ValueError("Expected finite AP50 values between 0 and 1 in metrics.json")
    scores.append(sum(scores) / 2)
    paper = EXPECTED[model][dataset]
    observed = [round(x, 2) for x in scores]
    return {
        "model": model,
        "dataset": dataset,
        "frames": size,
        "order": ["RGB", "RDM", "Avg"],
        "paper": paper,
        "raw_percent": scores,
        "rounded": observed,
        "matches_to_two_decimals": observed == paper,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=EXPECTED, required=True)
    parser.add_argument("--dataset", choices=["FloW-RI", "CARRADA", "RADIal"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory produced by tools/test.py"
    )
    try:
        result = check(**vars(parser.parse_args()))
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["matches_to_two_decimals"] else 1)
