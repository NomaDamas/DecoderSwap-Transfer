from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .benchmark import MAX_TASKS, generate_examples
from .run_experiments import Config, predict, train_once


def semantic_predictions(logits: np.ndarray, n_agents: int, n_tasks: int) -> list[int]:
    scores = np.concatenate(
        [logits[:n_agents, :n_tasks], logits[:n_agents, MAX_TASKS : MAX_TASKS + 1]],
        axis=-1,
    )
    return scores.argmax(axis=-1).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("research/team_transfer/results/raw_results.json"))
    parser.add_argument("--output", type=Path, default=Path("research/team_transfer/results/qualitative_joint_ood.json"))
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    selected = {
        row["method"]: Config(**row["config"])
        for row in payload["results"]
        if row["seed"] == args.seed and row["method"] in {"mean_pool", "set_transformer", "primitive_set"}
    }
    device = torch.device("cpu")
    examples = generate_examples(5, args.seed * 1000 + 777, "joint_ood")
    predictions = {}
    for method, config in selected.items():
        model, _ = train_once(method, config, args.seed, device)
        logits = predict(model, examples, device)
        predictions[method] = [
            semantic_predictions(logits[index], len(example.agents), len(example.tasks))
            for index, example in enumerate(examples)
        ]
    rows = []
    for index, example in enumerate(examples):
        rows.append(
            {
                "example": index,
                "agent_capabilities": np.round(example.agents, 3).tolist(),
                "task_demands": np.round(example.tasks[:, :4], 3).tolist(),
                "oracle_assignment": example.labels.tolist(),
                "predictions": {method: values[index] for method, values in predictions.items()},
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
