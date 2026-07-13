from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .benchmark import (
    assignment_metrics,
    generate_examples,
    intervene_capabilities,
    pad_batch,
)
from .models import build_model


METHODS = (
    "fixed_id",
    "independent",
    "mean_pool",
    "capability_hypernet",
    "set_transformer",
    "set_transformer_capacity",
    "primitive_set",
    "primitive_no_capability",
    "pma_2",
    "pma_4",
    "pma_8",
    "transport_set",
)
SPLITS = (
    "iid",
    "size_small",
    "size_large",
    "capability_shift",
    "task_composition",
    "dropout",
    "joint_ood",
)


@dataclass(frozen=True)
class Config:
    hidden: int
    learning_rate: float
    epochs: int


CANDIDATES = (
    Config(hidden=48, learning_rate=3e-3, epochs=24),
    Config(hidden=64, learning_rate=2e-3, epochs=32),
    Config(hidden=96, learning_rate=1e-3, epochs=40),
)
CAPACITY_MATCHED_CANDIDATES = (
    Config(hidden=96, learning_rate=2e-3, epochs=32),
    Config(hidden=104, learning_rate=1.5e-3, epochs=36),
    Config(hidden=112, learning_rate=1e-3, epochs=40),
)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tensor_batch(batch, device):
    padded = pad_batch(batch)
    return {
        key: torch.as_tensor(value, device=device)
        for key, value in padded.items()
        if key != "oracle_utility"
    }


def train_once(
    method: str,
    config: Config,
    seed: int,
    device: torch.device,
    *,
    include_type_one_hot: bool,
):
    seed_all(seed)
    train = generate_examples(
        1600,
        seed * 100 + 1,
        "train",
        include_type_one_hot=include_type_one_hot,
    )
    validation = generate_examples(
        400,
        seed * 100 + 2,
        "iid",
        include_type_one_hot=include_type_one_hot,
    )
    model = build_model(method, config.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    loader = DataLoader(train, batch_size=128, shuffle=True, collate_fn=list)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    for _ in range(config.epochs):
        model.train()
        for examples in loader:
            batch = tensor_batch(examples, device)
            logits = model(batch["agents"], batch["tasks"], batch["agent_mask"], batch["task_mask"])
            loss = loss_fn(logits.flatten(0, 1), batch["labels"].flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    metrics = evaluate(model, validation, device)
    return model, metrics


@torch.no_grad()
def predict(model, examples, device):
    model.eval()
    chunks = []
    for start in range(0, len(examples), 256):
        batch = tensor_batch(examples[start : start + 256], device)
        logits = model(batch["agents"], batch["tasks"], batch["agent_mask"], batch["task_mask"])
        chunks.append(logits.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def evaluate(model, examples, device, *, decoder: str = "independent"):
    return assignment_metrics(
        predict(model, examples, device),
        examples,
        decoder=decoder,
    )


def evaluate_intervention(
    model,
    observed_examples,
    truth_examples,
    device,
    *,
    decoder: str = "independent",
):
    return assignment_metrics(
        predict(model, observed_examples, device),
        truth_examples,
        decoder=decoder,
    )


def permutation_error(model, examples, device, seed):
    rng = np.random.default_rng(seed)
    errors = []
    model.eval()
    with torch.no_grad():
        for example in examples[:100]:
            permutation = rng.permutation(len(example.agents))
            inverse = np.argsort(permutation)
            permuted = type(example)(
                agents=example.agents[permutation],
                tasks=example.tasks,
                labels=example.labels[permutation],
                oracle_utility=example.oracle_utility,
            )
            original_logits = predict(model, [example], device)[0, : len(example.agents)]
            permuted_logits = predict(model, [permuted], device)[0, : len(example.agents)][inverse]
            errors.append(float(np.abs(original_logits - permuted_logits).max()))
    return float(np.mean(errors))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("research/team_transfer/results/raw_results.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 41, 53])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    one_hot_group = parser.add_mutually_exclusive_group()
    one_hot_group.add_argument(
        "--task-one-hot",
        dest="include_type_one_hot",
        action="store_true",
    )
    one_hot_group.add_argument(
        "--no-task-one-hot",
        dest="include_type_one_hot",
        action="store_false",
    )
    parser.set_defaults(include_type_one_hot=False)
    args = parser.parse_args()
    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    results = []
    include_type_one_hot = args.include_type_one_hot
    for seed in args.seeds:
        for method in args.methods:
            method_candidates = (
                CAPACITY_MATCHED_CANDIDATES
                if method == "set_transformer_capacity"
                else CANDIDATES
            )
            candidates = method_candidates[:2] if args.quick else method_candidates
            trials = []
            for candidate_index, config in enumerate(candidates):
                model, validation = train_once(
                    method,
                    config,
                    seed,
                    device,
                    include_type_one_hot=include_type_one_hot,
                )
                trials.append((validation["utility_ratio"], candidate_index, config, model, validation))
            _, candidate_index, config, model, validation = max(trials, key=lambda row: row[0])
            row = {
                "seed": seed,
                "method": method,
                "selected_candidate": candidate_index,
                "config": asdict(config),
                "validation": validation,
                "candidate_validations": [
                    {
                        "candidate_index": trial_candidate_index,
                        "config": asdict(trial_config),
                        "validation": trial_validation,
                    }
                    for (
                        _,
                        trial_candidate_index,
                        trial_config,
                        _,
                        trial_validation,
                    ) in trials
                ],
                "tests": {},
                "tests_hungarian": {},
                "capability_input_corruptions": {},
                "capability_counterfactuals": {},
            }
            for split_index, split in enumerate(SPLITS):
                examples = generate_examples(
                    500,
                    seed * 1000 + 100 + split_index,
                    split,
                    include_type_one_hot=include_type_one_hot,
                )
                row["tests"][split] = evaluate(model, examples, device)
                row["tests_hungarian"][split] = evaluate(
                    model,
                    examples,
                    device,
                    decoder="hungarian",
                )
                row.setdefault("tests_sinkhorn", {})[split] = evaluate(
                    model,
                    examples,
                    device,
                    decoder="sinkhorn",
                )
                if split in {"iid", "size_large", "joint_ood"}:
                    corrupted = intervene_capabilities(
                        examples,
                        seed=seed * 10000 + split_index * 10,
                        mode="noise",
                    )
                    row["capability_input_corruptions"][split] = {
                        "noise": evaluate_intervention(
                            model,
                            corrupted,
                            examples,
                            device,
                        )
                    }
                    counterfactual = intervene_capabilities(
                        examples,
                        seed=seed * 10000 + split_index * 10,
                        mode="noise",
                        relabel=True,
                    )
                    row["capability_counterfactuals"][split] = {
                        "noise": evaluate(
                            model,
                            counterfactual,
                            device,
                        )
                    }
            permutation_examples = generate_examples(
                100,
                seed * 1000 + 999,
                "iid",
                include_type_one_hot=include_type_one_hot,
            )
            row["permutation_max_logit_error"] = permutation_error(
                model, permutation_examples, device, seed + 9000
            )
            row["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
            results.append(row)
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "method": method,
                        "config": asdict(config),
                        "iid_utility": row["tests"]["iid"]["utility_ratio"],
                        "large_utility": row["tests"]["size_large"]["utility_ratio"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    payload = {
        "device": str(device),
        "methods": list(args.methods),
        "splits": list(SPLITS),
        "seeds": args.seeds,
        "benchmark_variant": {
            "include_task_type_one_hot": include_type_one_hot,
        },
        "candidate_configs": {
            method: [
                asdict(config)
                for config in (
                    CAPACITY_MATCHED_CANDIDATES
                    if method == "set_transformer_capacity"
                    else CANDIDATES
                )
            ]
            for method in args.methods
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
