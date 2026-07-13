from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = ("normalized_return", "task_completion", "action_accuracy")
COMPARISONS = (
    ("transfer_frozen", "scratch"),
    ("transfer_finetune", "scratch"),
    ("transfer_frozen", "transfer_shuffled"),
    ("transfer_finetune", "transfer_shuffled"),
)


def paired_interval(values: list[float], seed: int = 20260712) -> list[float]:
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    samples = rng.choice(array, size=(20_000, len(array)), replace=True).mean(axis=1)
    return [float(value) for value in np.quantile(samples, [0.025, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for path in sorted((args.campaign_dir / "shards" / "sequential").glob("*.json")):
        if path.name.endswith(".raw.json"):
            continue
        payload = json.loads(path.read_text())
        result = payload["results"]["results"][0]
        heldout = result["rollout_eval"]["heldout"]
        rows.append(
            {
                "seed": int(result["seed"]),
                "method": result["method"],
                **{metric: float(heldout[metric]) for metric in METRICS},
            }
        )
    by_method: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for row in rows:
        by_method[row["method"]][row["seed"]] = row

    summary = {}
    for method, seed_rows in sorted(by_method.items()):
        summary[method] = {
            metric: {
                "mean": float(np.mean([row[metric] for row in seed_rows.values()])),
                "std": float(np.std([row[metric] for row in seed_rows.values()], ddof=1)),
            }
            for metric in METRICS
        }

    paired = {}
    for left, right in COMPARISONS:
        shared = sorted(set(by_method[left]) & set(by_method[right]))
        paired[f"{left}_minus_{right}"] = {}
        for metric in METRICS:
            differences = [
                by_method[left][seed][metric] - by_method[right][seed][metric]
                for seed in shared
            ]
            paired[f"{left}_minus_{right}"][metric] = {
                "mean": float(np.mean(differences)),
                "interval_95": paired_interval(differences),
                "per_seed": dict(zip(map(str, shared), differences)),
            }

    frozen_vs_scratch = paired["transfer_frozen_minus_scratch"]["normalized_return"]
    frozen_vs_shuffle = paired["transfer_frozen_minus_transfer_shuffled"]["normalized_return"]
    completion = summary["transfer_frozen"]["task_completion"]["mean"]
    verdict = {
        "transfer_signal": (
            frozen_vs_scratch["mean"] > 0
            and frozen_vs_shuffle["mean"] > 0
            and frozen_vs_scratch["interval_95"][0] > 0
        ),
        "environment_solved": completion >= 0.5,
        "tier_a_allowed": False,
        "tier_b_candidate": (
            frozen_vs_scratch["mean"] > 0
            and frozen_vs_shuffle["mean"] > 0
            and completion > summary["scratch"]["task_completion"]["mean"]
        ),
        "claim_boundary": (
            "Local CPU evidence may support a narrow low-data sequential transfer signal. "
            "Absolute task completion is low and no four-A100 artifact was retrieved."
        ),
    }
    output = {
        "campaign_dir": str(args.campaign_dir),
        "seeds": sorted({row["seed"] for row in rows}),
        "summary": summary,
        "paired": paired,
        "verdict": verdict,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    with args.output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("seed", "method", *METRICS))
        writer.writeheader()
        writer.writerows(rows)
    table_path = Path("paper/tables/sequential_transfer_table.tex")
    table_path.parent.mkdir(parents=True, exist_ok=True)
    labels = {
        "scratch": "Scratch",
        "capability_ablated": "No capability",
        "transfer_shuffled": "Shuffled transfer",
        "transfer_frozen": "Frozen transfer",
        "transfer_finetune": "Fine-tuned transfer",
    }
    order = (
        "scratch",
        "capability_ablated",
        "transfer_shuffled",
        "transfer_frozen",
        "transfer_finetune",
    )
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Method & Return ratio $\uparrow$ & Completion $\uparrow$ & Accuracy $\uparrow$ \\",
        r"\midrule",
    ]
    for method in order:
        stats = summary[method]
        lines.append(
            f"{labels[method]} & "
            f"{stats['normalized_return']['mean']:.2f} & "
            f"{stats['task_completion']['mean']:.3f} & "
            f"{stats['action_accuracy']['mean']:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    table_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
