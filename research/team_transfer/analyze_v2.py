from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent / "results"
PAPER = ROOT / "paper"
PAPER_TABLES = PAPER / "tables"
PAPER_FIGURES = PAPER / "figures"
SEEDS = (11, 23, 37, 41, 53)
SPLITS = (
    "iid",
    "size_small",
    "size_large",
    "capability_shift",
    "task_composition",
    "dropout",
    "joint_ood",
)
DISPLAY_SPLITS = {
    "iid": "IID",
    "size_small": "Size-S",
    "size_large": "Size-L",
    "capability_shift": "Capability",
    "task_composition": "Task",
    "dropout": "Dropout",
    "joint_ood": "Joint",
}


def load_variant(name: str) -> dict:
    if name == "noonehot":
        for filename in (
            "raw_results_v5_auditable_noonehot.json",
            "raw_results_v4_counterfactual_noonehot.json",
            "raw_results_v3_decoders_noonehot.json",
        ):
            path = RESULTS / filename
            if path.exists():
                return json.loads(path.read_text())
    return json.loads((RESULTS / f"raw_results_v2_{name}.json").read_text())


def selected_rows(payload: dict) -> dict[tuple[int, str], dict]:
    by_seed_method = {
        (row["seed"], row["method"]): row
        for row in payload["results"]
    }
    for row in payload["results"]:
        candidates = row.get("candidate_validations")
        if not candidates:
            continue
        expected = max(
            candidates,
            key=lambda candidate: candidate["validation"]["utility_ratio"],
        )["candidate_index"]
        if row["selected_candidate"] != expected:
            raise ValueError(
                f"selection audit failed for seed={row['seed']} method={row['method']}"
            )
    selected = {}
    for seed in SEEDS:
        selected[(seed, "set_transformer")] = by_seed_method[(seed, "set_transformer")]
        selected[(seed, "transport_set")] = by_seed_method[(seed, "transport_set")]
        pma_rows = [
            by_seed_method[(seed, method)]
            for method in ("pma_2", "pma_4", "pma_8")
        ]
        selected[(seed, "pma_validation_selected")] = max(
            pma_rows,
            key=lambda row: row["validation"]["utility_ratio"],
        )
    return selected


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=1))


def paired_interval(values: list[float], seed: int) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    bootstrap = np.asarray(
        [rng.choice(array, len(array), replace=True).mean() for _ in range(20000)]
    )
    return {
        "mean": float(array.mean()),
        "bootstrap_95_low": float(np.quantile(bootstrap, 0.025)),
        "bootstrap_95_high": float(np.quantile(bootstrap, 0.975)),
    }


def main() -> None:
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    variants = {
        "onehot": load_variant("onehot"),
        "noonehot": load_variant("noonehot"),
    }
    records = []
    effects = {}
    intervention_records = []
    selected_by_variant = {}

    for variant_name, payload in variants.items():
        selected = selected_rows(payload)
        selected_by_variant[variant_name] = selected
        effects[variant_name] = {}
        for method in ("set_transformer", "pma_validation_selected", "transport_set"):
            decoder_sources = [
                ("tests", "independent"),
                ("tests_hungarian", "hungarian"),
            ]
            if all(
                "tests_sinkhorn" in selected[(seed, method)]
                for seed in SEEDS
            ):
                decoder_sources.insert(1, ("tests_sinkhorn", "sinkhorn"))
            for decoder_key, decoder_name in decoder_sources:
                for split in SPLITS:
                    values = [
                        selected[(seed, method)][decoder_key][split]
                        for seed in SEEDS
                    ]
                    record = {
                        "variant": variant_name,
                        "method": method,
                        "decoder": decoder_name,
                        "split": split,
                        "n": len(SEEDS),
                    }
                    for metric in (
                        "agent_accuracy",
                        "task_completion",
                        "collision_rate",
                        "utility_ratio",
                    ):
                        mean, std = mean_std([value[metric] for value in values])
                        record[f"{metric}_mean"] = mean
                        record[f"{metric}_std"] = std
                    records.append(record)

            for split in ("iid", "size_large", "joint_ood"):
                normal = [
                    selected[(seed, method)]["tests"][split]["utility_ratio"]
                    for seed in SEEDS
                ]
                if all(
                    "capability_input_corruptions" in selected[(seed, method)]
                    for seed in SEEDS
                ):
                    intervention_sources = (
                        ("noise_corruption", "capability_input_corruptions"),
                        ("noise_relabel", "capability_counterfactuals"),
                    )
                else:
                    intervention_sources = (
                        ("shuffle", "capability_interventions"),
                        ("noise", "capability_interventions"),
                    )
                for intervention, source_key in intervention_sources:
                    source_intervention = (
                        "noise"
                        if intervention in {"noise_corruption", "noise_relabel"}
                        else intervention
                    )
                    perturbed = [
                        selected[(seed, method)][source_key][split][
                            source_intervention
                        ]["utility_ratio"]
                        for seed in SEEDS
                    ]
                    intervention_records.append(
                        {
                            "variant": variant_name,
                            "method": method,
                            "split": split,
                            "intervention": intervention,
                            "normal_mean": float(np.mean(normal)),
                            "intervened_mean": float(np.mean(perturbed)),
                            "utility_drop_mean": float(
                                np.mean(np.asarray(normal) - np.asarray(perturbed))
                            ),
                        }
                    )

        for split_index, split in enumerate(SPLITS):
            transport = [
                selected[(seed, "transport_set")]["tests"][split]["utility_ratio"]
                for seed in SEEDS
            ]
            pma = [
                selected[(seed, "pma_validation_selected")]["tests"][split][
                    "utility_ratio"
                ]
                for seed in SEEDS
            ]
            set_hungarian = [
                selected[(seed, "set_transformer")]["tests_hungarian"][split][
                    "utility_ratio"
                ]
                for seed in SEEDS
            ]
            effects[variant_name][split] = {
                "transport_minus_pma": paired_interval(
                    list(np.asarray(transport) - np.asarray(pma)),
                    20260712 + split_index,
                ),
                "transport_independent_minus_set_hungarian": paired_interval(
                    list(np.asarray(transport) - np.asarray(set_hungarian)),
                    20260812 + split_index,
                ),
            }

    summary_path = RESULTS / "summary_v2.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (RESULTS / "summary_v2.json").write_text(
        json.dumps(records, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (RESULTS / "paired_effects_v2.json").write_text(
        json.dumps(effects, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (RESULTS / "capability_interventions_v2.json").write_text(
        json.dumps(intervention_records, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    make_figure(records)
    make_tables(records, intervention_records)
    make_macros(records, effects)


def find_record(records, *, variant, method, decoder, split):
    return next(
        row
        for row in records
        if row["variant"] == variant
        and row["method"] == method
        and row["decoder"] == decoder
        and row["split"] == split
    )


def make_figure(records: list[dict]) -> None:
    methods = (
        ("set_transformer", "Set"),
        ("pma_validation_selected", "PMA"),
        ("transport_set", "Transport"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
    x = np.arange(len(SPLITS))
    width = 0.24
    for index, (method, label) in enumerate(methods):
        means = [
            find_record(
                records,
                variant="noonehot",
                method=method,
                decoder="independent",
                split=split,
            )["utility_ratio_mean"]
            for split in SPLITS
        ]
        stds = [
            find_record(
                records,
                variant="noonehot",
                method=method,
                decoder="independent",
                split=split,
            )["utility_ratio_std"]
            for split in SPLITS
        ]
        axes[0].bar(
            x + (index - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=2,
            label=label,
        )
    axes[0].set_xticks(x, [DISPLAY_SPLITS[split] for split in SPLITS], rotation=35, ha="right")
    axes[0].set_ylim(0.6, 1.02)
    axes[0].set_ylabel("Oracle-normalized utility")
    axes[0].set_title("No task-type one-hot")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7)

    key_splits = ("iid", "size_large", "joint_ood")
    x_key = np.arange(len(key_splits))
    for index, (method, label) in enumerate(methods):
        gaps = []
        for split in key_splits:
            independent = find_record(
                records,
                variant="noonehot",
                method=method,
                decoder="independent",
                split=split,
            )["utility_ratio_mean"]
            hungarian = find_record(
                records,
                variant="noonehot",
                method=method,
                decoder="hungarian",
                split=split,
            )["utility_ratio_mean"]
            gaps.append(hungarian - independent)
        axes[1].bar(x_key + (index - 1) * width, gaps, width, label=label)
    axes[1].set_xticks(x_key, [DISPLAY_SPLITS[split] for split in key_splits])
    axes[1].set_ylabel("Hungarian swap gain")
    axes[1].set_title("Hungarian utility minus independent")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS / "transport_generalization_v2.pdf", bbox_inches="tight")
    fig.savefig(RESULTS / "transport_generalization_v2.png", dpi=180, bbox_inches="tight")
    fig.savefig(PAPER_FIGURES / "transport_generalization.pdf", bbox_inches="tight")
    fig.savefig(
        PAPER_FIGURES / "transport_generalization.png",
        dpi=180,
        bbox_inches="tight",
    )


def fmt(mean: float, std: float) -> str:
    return f"{mean:.3f}$\\pm${std:.3f}"


def make_tables(records: list[dict], interventions: list[dict]) -> None:
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Split & Set & PMA-val & Transport \\",
        r"\midrule",
    ]
    for split in SPLITS:
        cells = []
        for method in ("set_transformer", "pma_validation_selected", "transport_set"):
            row = find_record(
                records,
                variant="noonehot",
                method=method,
                decoder="independent",
                split=split,
            )
            cells.append(fmt(row["utility_ratio_mean"], row["utility_ratio_std"]))
        lines.append(f"{DISPLAY_SPLITS[split]} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (PAPER_TABLES / "results_v2_table.tex").write_text("\n".join(lines) + "\n")

    decoder_lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Split & Method & Indep. & Sinkhorn & Hungarian & Gap \\",
        r"\midrule",
    ]
    for split in ("iid", "size_large", "joint_ood"):
        for method, label in (
            ("set_transformer", "Set"),
            ("pma_validation_selected", "PMA-val"),
            ("transport_set", "Transport"),
        ):
            independent = find_record(
                records,
                variant="noonehot",
                method=method,
                decoder="independent",
                split=split,
            )
            hungarian = find_record(
                records,
                variant="noonehot",
                method=method,
                decoder="hungarian",
                split=split,
            )
            sinkhorn = find_record(
                records,
                variant="noonehot",
                method=method,
                decoder="sinkhorn",
                split=split,
            )
            gap = hungarian["utility_ratio_mean"] - independent["utility_ratio_mean"]
            decoder_lines.append(
                f"{DISPLAY_SPLITS[split]} & {label} & "
                f"{independent['utility_ratio_mean']:.3f} & "
                f"{sinkhorn['utility_ratio_mean']:.3f} & "
                f"{hungarian['utility_ratio_mean']:.3f} & {gap:+.3f} \\\\"
            )
    decoder_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (PAPER_TABLES / "decoder_v2_table.tex").write_text(
        "\n".join(decoder_lines) + "\n"
    )

    intervention_lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Method & Normal & Corrupted & Relabeled \\",
        r"\midrule",
    ]
    for method, label in (
        ("set_transformer", "Set"),
        ("pma_validation_selected", "PMA-val"),
        ("transport_set", "Transport"),
    ):
        normal = next(
            row["normal_mean"]
            for row in interventions
            if row["variant"] == "noonehot"
            and row["method"] == method
            and row["split"] == "joint_ood"
            and row["intervention"] == "noise_corruption"
        )
        corrupted = next(
            row["intervened_mean"]
            for row in interventions
            if row["variant"] == "noonehot"
            and row["method"] == method
            and row["split"] == "joint_ood"
            and row["intervention"] == "noise_corruption"
        )
        relabeled = next(
            row["intervened_mean"]
            for row in interventions
            if row["variant"] == "noonehot"
            and row["method"] == method
            and row["split"] == "joint_ood"
            and row["intervention"] == "noise_relabel"
        )
        intervention_lines.append(
            f"{label} & {normal:.3f} & {corrupted:.3f} & {relabeled:.3f} \\\\"
        )
    intervention_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (PAPER_TABLES / "intervention_v2_table.tex").write_text(
        "\n".join(intervention_lines) + "\n"
    )


def make_macros(records: list[dict], effects: dict) -> None:
    def utility(method: str, split: str, decoder: str = "independent") -> float:
        return find_record(
            records,
            variant="noonehot",
            method=method,
            decoder=decoder,
            split=split,
        )["utility_ratio_mean"]

    joint_effect = effects["noonehot"]["joint_ood"]["transport_minus_pma"]
    set_h_effect = effects["noonehot"]["joint_ood"][
        "transport_independent_minus_set_hungarian"
    ]
    macros = [
        rf"\newcommand{{\TransportLarge}}{{{utility('transport_set', 'size_large'):.3f}}}",
        rf"\newcommand{{\PMALarge}}{{{utility('pma_validation_selected', 'size_large'):.3f}}}",
        rf"\newcommand{{\TransportJoint}}{{{utility('transport_set', 'joint_ood'):.3f}}}",
        rf"\newcommand{{\PMAJoint}}{{{utility('pma_validation_selected', 'joint_ood'):.3f}}}",
        rf"\newcommand{{\SetHungJoint}}{{{utility('set_transformer', 'joint_ood', 'hungarian'):.3f}}}",
        rf"\newcommand{{\JointTransportDelta}}{{{joint_effect['mean']:+.3f}}}",
        rf"\newcommand{{\JointTransportLow}}{{{joint_effect['bootstrap_95_low']:+.3f}}}",
        rf"\newcommand{{\JointTransportHigh}}{{{joint_effect['bootstrap_95_high']:+.3f}}}",
        rf"\newcommand{{\JointSetHungDelta}}{{{set_h_effect['mean']:+.3f}}}",
        rf"\newcommand{{\JointSetHungLow}}{{{set_h_effect['bootstrap_95_low']:+.3f}}}",
        rf"\newcommand{{\JointSetHungHigh}}{{{set_h_effect['bootstrap_95_high']:+.3f}}}",
    ]
    (PAPER_TABLES / "results_v2_macros.tex").write_text(
        "\n".join(macros) + "\n"
    )


if __name__ == "__main__":
    main()
