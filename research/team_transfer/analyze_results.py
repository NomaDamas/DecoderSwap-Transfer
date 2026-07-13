from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("research/team_transfer/results/raw_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("research/team_transfer/results"))
    parser.add_argument("--paper-dir", type=Path, default=Path("paper"))
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    for row in payload["results"]:
        for split, metrics in row["tests"].items():
            grouped[(row["method"], split)].append(metrics)

    records = []
    for (method, split), rows in sorted(grouped.items()):
        record = {"method": method, "split": split, "n": len(rows)}
        for metric in ("agent_accuracy", "task_completion", "collision_rate", "utility_ratio"):
            values = np.asarray([row[metric] for row in rows], dtype=np.float64)
            record[f"{metric}_mean"] = float(values.mean())
            record[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        records.append(record)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = args.output_dir / "summary.json"
    summary_csv = args.output_dir / "summary.csv"
    summary_json.write_text(json.dumps(records, indent=2, sort_keys=True), encoding="utf-8")
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    preferred_order = (
        "fixed_id",
        "independent",
        "mean_pool",
        "set_transformer",
        "set_transformer_capacity",
        "primitive_set",
        "primitive_no_capability",
    )
    methods = [method for method in preferred_order if method in payload["methods"]]
    splits = payload["splits"]
    width = 0.105
    x = np.arange(len(splits))
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    for index, method in enumerate(methods):
        means = [
            next(row["utility_ratio_mean"] for row in records if row["method"] == method and row["split"] == split)
            for split in splits
        ]
        stds = [
            next(row["utility_ratio_std"] for row in records if row["method"] == method and row["split"] == split)
            for split in splits
        ]
        ax.bar(x + (index - (len(methods) - 1) / 2) * width, means, width, yerr=stds, capsize=2, label=method)
    ax.set_ylabel("Oracle-normalized utility")
    ax.set_xticks(x, [split.replace("_", "\n") for split in splits])
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout()
    fig.savefig(args.output_dir / "utility_generalization.pdf", bbox_inches="tight")
    fig.savefig(args.output_dir / "utility_generalization.png", dpi=180, bbox_inches="tight")

    args.paper_dir.mkdir(parents=True, exist_ok=True)
    table_splits = (
        "iid",
        "size_small",
        "size_large",
        "capability_shift",
        "task_composition",
        "dropout",
        "joint_ood",
    )
    display = {
        "fixed_id": "Fixed-ID",
        "independent": "Independent",
        "mean_pool": "Mean pool",
        "set_transformer": "Set Transformer",
        "set_transformer_capacity": "Set Transformer (cap.-matched)",
        "primitive_set": "PrimitiveSet (ours)",
        "primitive_no_capability": "Ours, no capability",
    }
    table_labels = {
        "iid": "IID",
        "size_small": "Size-S",
        "size_large": "Size-L",
        "capability_shift": "Cap.",
        "task_composition": "Task",
        "dropout": "Drop",
        "joint_ood": "Joint",
    }
    table_methods = (
        "set_transformer",
        "set_transformer_capacity",
        "primitive_set",
    )
    table_lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Split & Set & Set-cap. & PrimitiveSet \\",
        r"\midrule",
    ]
    for split in table_splits:
        cells = []
        for method in table_methods:
            row = next(item for item in records if item["method"] == method and item["split"] == split)
            cells.append(f"{row['utility_ratio_mean']:.3f}$\\pm${row['utility_ratio_std']:.3f}")
        table_lines.append(f"{table_labels[split]} & " + " & ".join(cells) + r" \\")
    table_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (args.paper_dir / "results_table.tex").write_text("\n".join(table_lines) + "\n", encoding="utf-8")

    def mean(method, split, metric):
        row = next(item for item in records if item["method"] == method and item["split"] == split)
        return row[f"{metric}_mean"]

    primitive_joint = mean("primitive_set", "joint_ood", "utility_ratio")
    transformer_joint = mean("set_transformer", "joint_ood", "utility_ratio")
    capacity_joint = mean("set_transformer_capacity", "joint_ood", "utility_ratio")
    primitive_large = mean("primitive_set", "size_large", "utility_ratio")
    transformer_large = mean("set_transformer", "size_large", "utility_ratio")
    capacity_large = mean("set_transformer_capacity", "size_large", "utility_ratio")
    primitive_completion = mean("primitive_set", "joint_ood", "task_completion")
    transformer_completion = mean("set_transformer", "joint_ood", "task_completion")
    by_seed = {
        (row["seed"], row["method"]): row
        for row in payload["results"]
    }

    def paired_interval(split):
        differences = np.asarray(
            [
                by_seed[(seed, "primitive_set")]["tests"][split]["utility_ratio"]
                - by_seed[(seed, "set_transformer")]["tests"][split]["utility_ratio"]
                for seed in payload["seeds"]
            ],
            dtype=np.float64,
        )
        rng = np.random.default_rng(20260712)
        bootstrap = np.asarray(
            [rng.choice(differences, len(differences), replace=True).mean() for _ in range(20000)]
        )
        return float(differences.mean()), float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))

    intervals = {split: paired_interval(split) for split in splits}
    joint_effect, joint_low, joint_high = intervals["joint_ood"]
    large_effect, large_low, large_high = intervals["size_large"]
    paired_effects = {
        "primitive_set_minus_set_transformer": {
            split: {
                "mean": effect,
                "bootstrap_95_low": low,
                "bootstrap_95_high": high,
            }
            for split, (effect, low, high) in intervals.items()
        },
        "bootstrap_resamples": 20000,
        "paired_seeds": payload["seeds"],
    }
    (args.output_dir / "paired_effects.json").write_text(
        json.dumps(paired_effects, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    macros = [
        rf"\newcommand{{\OursJoint}}{{{primitive_joint:.3f}}}",
        rf"\newcommand{{\SetJoint}}{{{transformer_joint:.3f}}}",
        rf"\newcommand{{\SetCapJoint}}{{{capacity_joint:.3f}}}",
        rf"\newcommand{{\JointDelta}}{{{primitive_joint - transformer_joint:+.3f}}}",
        rf"\newcommand{{\JointCILow}}{{{joint_low:+.3f}}}",
        rf"\newcommand{{\JointCIHigh}}{{{joint_high:+.3f}}}",
        rf"\newcommand{{\OursLarge}}{{{primitive_large:.3f}}}",
        rf"\newcommand{{\SetLarge}}{{{transformer_large:.3f}}}",
        rf"\newcommand{{\SetCapLarge}}{{{capacity_large:.3f}}}",
        rf"\newcommand{{\LargeDelta}}{{{primitive_large - transformer_large:+.3f}}}",
        rf"\newcommand{{\LargeCILow}}{{{large_low:+.3f}}}",
        rf"\newcommand{{\LargeCIHigh}}{{{large_high:+.3f}}}",
        rf"\newcommand{{\OursJointCompletion}}{{{primitive_completion:.3f}}}",
        rf"\newcommand{{\SetJointCompletion}}{{{transformer_completion:.3f}}}",
    ]
    (args.paper_dir / "results_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
    print(summary_json)
    print(summary_csv)


if __name__ == "__main__":
    main()
