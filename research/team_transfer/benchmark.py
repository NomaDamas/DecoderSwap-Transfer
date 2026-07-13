from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment


CAPABILITY_DIM = 4
TASK_TYPES = 4
MAX_AGENTS = 8
MAX_TASKS = 5


@dataclass(frozen=True)
class Example:
    agents: np.ndarray
    tasks: np.ndarray
    labels: np.ndarray
    oracle_utility: float


SEEN_COMPOSITIONS = (
    (0, 1),
    (0, 2),
    (1, 3),
    (0, 1, 2),
    (0, 2, 3),
    (1, 2, 3),
    (0, 1, 2, 3),
)
HELDOUT_COMPOSITIONS = ((0, 3), (1, 2), (0, 1, 3), (0, 2, 2, 3))


def _task_vector(
    task_type: int,
    rng: np.random.Generator,
    *,
    include_type_one_hot: bool = False,
) -> np.ndarray:
    demand = np.full(CAPABILITY_DIM, 0.08, dtype=np.float32)
    demand[task_type] = 0.82
    demand[(task_type + 1) % CAPABILITY_DIM] = 0.28
    demand += rng.normal(0.0, 0.025, size=CAPABILITY_DIM).astype(np.float32)
    demand = np.clip(demand, 0.0, 1.0)
    type_one_hot = np.eye(TASK_TYPES, dtype=np.float32)[task_type]
    if not include_type_one_hot:
        type_one_hot.fill(0.0)
    priority = np.asarray([rng.uniform(0.75, 1.25)], dtype=np.float32)
    return np.concatenate([demand, type_one_hot, priority])


def _agent_capabilities(
    n_agents: int,
    rng: np.random.Generator,
    *,
    split: str,
) -> np.ndarray:
    if split == "capability_shift":
        specialties = rng.integers(0, CAPABILITY_DIM, size=n_agents)
        caps = rng.beta(1.2, 3.5, size=(n_agents, CAPABILITY_DIM)).astype(np.float32)
        caps[np.arange(n_agents), specialties] = rng.uniform(0.82, 1.0, size=n_agents)
    else:
        caps = rng.beta(2.0, 2.0, size=(n_agents, CAPABILITY_DIM)).astype(np.float32)
    return caps


def _utility_matrix(agents: np.ndarray, tasks: np.ndarray) -> np.ndarray:
    demand = tasks[:, :CAPABILITY_DIM]
    priority = tasks[:, -1]
    fit = agents @ demand.T
    specialization = 0.35 * np.minimum(agents[:, None, :], demand[None, :, :]).sum(axis=-1)
    return (fit + specialization) * priority[None, :]


def oracle_assignment(agents: np.ndarray, tasks: np.ndarray) -> tuple[np.ndarray, float]:
    utility = _utility_matrix(agents, tasks)
    rows, cols = linear_sum_assignment(-utility)
    labels = np.full(len(agents), len(tasks), dtype=np.int64)
    labels[rows] = cols
    return labels, float(utility[rows, cols].sum())


def generate_examples(
    count: int,
    seed: int,
    split: str,
    *,
    include_type_one_hot: bool = False,
) -> list[Example]:
    rng = np.random.default_rng(seed)
    examples: list[Example] = []
    for _ in range(count):
        if split == "size_small":
            n_agents = 2
        elif split in {"size_large", "joint_ood"}:
            n_agents = int(rng.integers(7, 9))
        else:
            n_agents = int(rng.integers(3, 7))

        compositions = (
            HELDOUT_COMPOSITIONS
            if split in {"task_composition", "joint_ood"}
            else SEEN_COMPOSITIONS
        )
        composition = compositions[int(rng.integers(0, len(compositions)))]
        task_types = tuple(composition[: min(len(composition), n_agents, MAX_TASKS)])
        if len(task_types) < 2:
            task_types = (task_types[0], (task_types[0] + 1) % TASK_TYPES)

        capability_split = "capability_shift" if split in {"capability_shift", "joint_ood"} else split
        agents = _agent_capabilities(n_agents, rng, split=capability_split)
        tasks = np.stack(
            [
                _task_vector(
                    task_type,
                    rng,
                    include_type_one_hot=include_type_one_hot,
                )
                for task_type in task_types
            ]
        )
        labels, oracle_utility = oracle_assignment(agents, tasks)

        if split in {"dropout", "joint_ood"} and n_agents > 3:
            assigned = np.flatnonzero(labels < len(tasks))
            removal = int(assigned[np.argmax(agents[assigned].max(axis=1))])
            agents = np.delete(agents, removal, axis=0)
            labels, oracle_utility = oracle_assignment(agents, tasks)

        examples.append(
            Example(
                agents=agents.astype(np.float32),
                tasks=tasks.astype(np.float32),
                labels=labels,
                oracle_utility=oracle_utility,
            )
        )
    return examples


def pad_batch(examples: Iterable[Example]) -> dict[str, np.ndarray]:
    items = list(examples)
    batch = len(items)
    task_dim = CAPABILITY_DIM + TASK_TYPES + 1
    agents = np.zeros((batch, MAX_AGENTS, CAPABILITY_DIM), dtype=np.float32)
    tasks = np.zeros((batch, MAX_TASKS, task_dim), dtype=np.float32)
    agent_mask = np.zeros((batch, MAX_AGENTS), dtype=bool)
    task_mask = np.zeros((batch, MAX_TASKS), dtype=bool)
    labels = np.full((batch, MAX_AGENTS), -100, dtype=np.int64)
    oracle = np.zeros(batch, dtype=np.float32)
    for index, item in enumerate(items):
        n_agents = len(item.agents)
        n_tasks = len(item.tasks)
        agents[index, :n_agents] = item.agents
        tasks[index, :n_tasks] = item.tasks
        agent_mask[index, :n_agents] = True
        task_mask[index, :n_tasks] = True
        canonical_labels = item.labels.copy()
        canonical_labels[canonical_labels == n_tasks] = MAX_TASKS
        labels[index, :n_agents] = canonical_labels
        oracle[index] = item.oracle_utility
    return {
        "agents": agents,
        "tasks": tasks,
        "agent_mask": agent_mask,
        "task_mask": task_mask,
        "labels": labels,
        "oracle_utility": oracle,
    }


def assignment_metrics(
    logits: np.ndarray,
    examples: list[Example],
    *,
    decoder: str = "independent",
) -> dict[str, float]:
    correct = 0
    total = 0
    completion = []
    collisions = []
    utility_ratios = []
    for batch_index, example in enumerate(examples):
        n_agents = len(example.agents)
        n_tasks = len(example.tasks)
        scores = np.concatenate(
            [
                logits[batch_index, :n_agents, :n_tasks],
                logits[batch_index, :n_agents, MAX_TASKS : MAX_TASKS + 1],
            ],
            axis=-1,
        )
        prediction = decode_assignment(scores, decoder=decoder)
        correct += int((prediction == example.labels).sum())
        total += n_agents

        selected_tasks = prediction[prediction < n_tasks]
        unique, counts = np.unique(selected_tasks, return_counts=True)
        collisions.append(float(np.maximum(counts - 1, 0).sum() / max(1, n_tasks)))
        completed = 0
        achieved = 0.0
        utility = _utility_matrix(example.agents, example.tasks)
        for task_index in range(n_tasks):
            agents_for_task = np.flatnonzero(prediction == task_index)
            if len(agents_for_task) == 1:
                completed += 1
                achieved += float(utility[agents_for_task[0], task_index])
        completion.append(completed / n_tasks)
        utility_ratios.append(achieved / max(example.oracle_utility, 1e-8))
    return {
        "agent_accuracy": correct / max(1, total),
        "task_completion": float(np.mean(completion)),
        "collision_rate": float(np.mean(collisions)),
        "utility_ratio": float(np.mean(utility_ratios)),
    }


def decode_assignment(scores: np.ndarray, *, decoder: str) -> np.ndarray:
    if decoder == "independent":
        return scores.argmax(axis=-1)
    if decoder == "sinkhorn":
        n_agents, output_dim = scores.shape
        n_tasks = output_dim - 1
        size = max(n_agents, n_tasks)
        transport_scores = np.zeros((size, size), dtype=np.float64)
        transport_scores[:n_agents, :n_tasks] = scores[:, :n_tasks]
        if size > n_tasks:
            transport_scores[:n_agents, n_tasks:] = scores[:, -1:]
        log_plan = transport_scores
        for _ in range(8):
            log_plan -= np.logaddexp.reduce(log_plan, axis=1, keepdims=True)
            log_plan -= np.logaddexp.reduce(log_plan, axis=0, keepdims=True)
        decoded_scores = np.concatenate(
            [
                log_plan[:n_agents, :n_tasks],
                np.logaddexp.reduce(
                    log_plan[:n_agents, n_tasks:],
                    axis=1,
                    keepdims=True,
                )
                if size > n_tasks
                else np.full((n_agents, 1), -np.inf),
            ],
            axis=1,
        )
        return decoded_scores.argmax(axis=-1)
    if decoder != "hungarian":
        raise ValueError(f"unknown decoder: {decoder}")

    n_agents, output_dim = scores.shape
    n_tasks = output_dim - 1
    idle_score = scores[:, -1:]
    augmented = np.concatenate(
        [scores[:, :n_tasks], np.repeat(idle_score, n_agents, axis=1)],
        axis=1,
    )
    rows, cols = linear_sum_assignment(-augmented)
    prediction = np.full(n_agents, n_tasks, dtype=np.int64)
    prediction[rows] = np.where(cols < n_tasks, cols, n_tasks)
    return prediction


def intervene_capabilities(
    examples: list[Example],
    *,
    seed: int,
    mode: str,
    noise_std: float = 0.25,
    relabel: bool = False,
) -> list[Example]:
    rng = np.random.default_rng(seed)
    intervened = []
    for example in examples:
        agents = example.agents.copy()
        if mode == "shuffle":
            agents = agents[rng.permutation(len(agents))]
        elif mode == "noise":
            agents = np.clip(
                agents + rng.normal(0.0, noise_std, size=agents.shape),
                0.0,
                1.0,
            ).astype(np.float32)
        else:
            raise ValueError(f"unknown capability intervention: {mode}")
        labels = example.labels
        oracle_utility = example.oracle_utility
        if relabel:
            labels, oracle_utility = oracle_assignment(agents, example.tasks)
        intervened.append(
            Example(
                agents=agents,
                tasks=example.tasks,
                labels=labels,
                oracle_utility=oracle_utility,
            )
        )
    return intervened
