from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


METRICS = ("normalized_return", "task_completion", "action_accuracy")
COMPARISONS = (
    ("set_transfer_frozen", "scratch"),
    ("set_transfer_finetune", "scratch"),
    ("set_transfer_frozen", "set_transfer_shuffled"),
    ("set_transfer_finetune", "set_transfer_shuffled"),
    ("transfer_frozen", "set_transfer_frozen"),
    ("transfer_finetune", "set_transfer_finetune"),
    ("transfer_shuffled", "set_transfer_shuffled"),
)


def paired_interval(values: list[float], seed: int = 20260713) -> list[float]:
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    samples = rng.choice(array, size=(20_000, len(array)), replace=True).mean(axis=1)
    return [float(value) for value in np.quantile(samples, [0.025, 0.975])]


def _result_rows_from_campaign(campaign_dir: Path) -> Iterable[Mapping[str, object]]:
    for path in sorted((campaign_dir / "shards" / "sequential").glob("*.json")):
        if path.name.endswith(".raw.json"):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        yield payload["results"]["results"][0]


def _result_rows_from_run(path: Path) -> Iterable[Mapping[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    yield from payload["results"]


def _metric_row(result: Mapping[str, object], source: str) -> dict[str, object]:
    heldout = result["rollout_eval"]["heldout"]  # type: ignore[index]
    return {
        "seed": int(result["seed"]),
        "method": str(result["method"]),
        "source": source,
        **{metric: float(heldout[metric]) for metric in METRICS},  # type: ignore[index]
    }


def summarize(rows: list[dict[str, object]]) -> dict[str, dict[str, dict[str, float]]]:
    by_method: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_method[str(row["method"])].append(row)
    return {
        method: {
            metric: {
                "mean": float(np.mean([float(row[metric]) for row in method_rows])),
                "std": float(np.std([float(row[metric]) for row in method_rows], ddof=1)),
            }
            for metric in METRICS
        }
        for method, method_rows in sorted(by_method.items())
    }


def paired(rows: list[dict[str, object]]) -> dict[str, dict[str, dict[str, object]]]:
    by_method_seed: dict[str, dict[int, dict[str, object]]] = defaultdict(dict)
    for row in rows:
        by_method_seed[str(row["method"])][int(row["seed"])] = row
    output = {}
    for left, right in COMPARISONS:
        shared = sorted(set(by_method_seed[left]) & set(by_method_seed[right]))
        if not shared:
            continue
        comparison = {}
        for metric in METRICS:
            differences = [
                float(by_method_seed[left][seed][metric]) - float(by_method_seed[right][seed][metric])
                for seed in shared
            ]
            comparison[metric] = {
                "mean": float(np.mean(differences)),
                "interval_95": paired_interval(differences),
                "per_seed": dict(zip(map(str, shared), differences)),
            }
        output[f"{left}_minus_{right}"] = comparison
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-campaign-dir", type=Path, required=True)
    parser.add_argument("--same-architecture-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = [
        _metric_row(result, "baseline_campaign")
        for result in _result_rows_from_campaign(args.baseline_campaign_dir)
    ]
    rows.extend(
        _metric_row(result, "same_architecture_run")
        for result in _result_rows_from_run(args.same_architecture_output)
    )
    method_names = {str(row["method"]) for row in rows}
    missing = sorted({method for pair in COMPARISONS for method in pair} - method_names)
    if missing:
        raise SystemExit(f"missing required methods for comparison: {missing}")

    paired_results = paired(rows)
    verdict = {
        "risk_target": "same-architecture transfer control for Environment B",
        "generic_set_pretraining_explains_transport_signal": (
            paired_results["set_transfer_frozen_minus_scratch"]["normalized_return"]["mean"] > 0
            and paired_results["transfer_frozen_minus_set_transfer_frozen"]["normalized_return"]["mean"] <= 0
        ),
        "transport_frozen_exceeds_set_frozen": (
            paired_results["transfer_frozen_minus_set_transfer_frozen"]["normalized_return"]["mean"] > 0
        ),
        "transport_finetune_exceeds_set_finetune": (
            paired_results["transfer_finetune_minus_set_transfer_finetune"]["normalized_return"]["mean"] > 0
        ),
        "descriptive_only": "Five paired seeds; intervals are bootstrap descriptions, not confirmatory tests.",
    }
    payload = {
        "baseline_campaign_dir": str(args.baseline_campaign_dir),
        "same_architecture_output": str(args.same_architecture_output),
        "seeds": sorted({int(row["seed"]) for row in rows}),
        "metrics": list(METRICS),
        "comparisons": [list(pair) for pair in COMPARISONS],
        "summary": summarize(rows),
        "paired": paired_results,
        "verdict": verdict,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("seed", "method", "source", *METRICS))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (str(row["method"]), int(row["seed"]))))


if __name__ == "__main__":
    main()
