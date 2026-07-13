from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .benchmark import CAPABILITY_DIM, MAX_AGENTS, MAX_TASKS, TASK_TYPES, generate_examples, pad_batch
from .models import TASK_DIM, build_model


DEFAULT_SEEDS = (11, 23, 37, 41, 53)
TRANSPORT_TRANSFER_METHODS = ("transfer_frozen", "transfer_finetune", "transfer_shuffled")
SET_TRANSFER_METHODS = ("set_transfer_frozen", "set_transfer_finetune", "set_transfer_shuffled")
TRANSFER_SOURCE_BY_METHOD = {
    **{method: "transport_set" for method in TRANSPORT_TRANSFER_METHODS},
    **{method: "set_transformer" for method in SET_TRANSFER_METHODS},
}
IGNORE_INDEX = -100
ACTION_SCAN = MAX_TASKS
ACTION_STABILIZE = MAX_TASKS + 1
ACTION_IDLE = MAX_TASKS + 2
ACTION_DIM = MAX_TASKS + 3
AGENT_EXTRA_DIM = 5
TASK_EXTRA_DIM = 6


@dataclass(frozen=True)
class SequentialSplitSpec:
    name: str
    programs: tuple[tuple[int, ...], ...]
    agent_range: tuple[int, int]
    hidden_probability: float
    failure_bias: float
    horizon: int


TRAIN_SPLIT = SequentialSplitSpec(
    name="train",
    programs=((0, 1, 2), (0, 2, 3), (1, 3, 0), (2, 0, 1, 3), (1, 2, 3, 0)),
    agent_range=(3, 7),
    hidden_probability=0.35,
    failure_bias=0.03,
    horizon=6,
)
HELDOUT_SPLIT = SequentialSplitSpec(
    name="heldout",
    programs=((0, 3, 1), (1, 2, 0), (3, 0, 2, 1), (2, 3, 1, 0), (0, 3, 2, 1, 3)),
    agent_range=(5, 8),
    hidden_probability=0.55,
    failure_bias=0.09,
    horizon=7,
)
SPLITS = {
    TRAIN_SPLIT.name: TRAIN_SPLIT,
    HELDOUT_SPLIT.name: HELDOUT_SPLIT,
}


@dataclass(frozen=True)
class SourcePretrainConfig:
    hidden: int = 64
    train_examples: int = 768
    validation_examples: int = 192
    batch_size: int = 128
    epochs: int = 10
    learning_rate: float = 2e-3


@dataclass(frozen=True)
class SequentialTrainConfig:
    hidden: int = 64
    train_episodes: int = 320
    eval_episodes: int = 96
    batch_size: int = 32
    epochs: int = 10
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4


@dataclass
class SequentialState:
    split: str
    horizon: int
    time_index: int
    slot_mask: torch.Tensor
    task_mask: torch.Tensor
    agent_caps: torch.Tensor
    agent_energy: torch.Tensor
    agent_reliability: torch.Tensor
    agent_familiarity: torch.Tensor
    agent_active: torch.Tensor
    agent_is_new: torch.Tensor
    replacement_pending: torch.Tensor
    replacement_cooldown: torch.Tensor
    reserve_caps: torch.Tensor
    reserve_reliability: torch.Tensor
    reserve_index: torch.Tensor
    task_demand_true: torch.Tensor
    task_priority: torch.Tensor
    task_required: torch.Tensor
    task_progress: torch.Tensor
    task_hazard: torch.Tensor
    task_visible: torch.Tensor
    task_types: torch.Tensor
    task_age: torch.Tensor
    failure_draws: torch.Tensor
    observation_noise: torch.Tensor
    cumulative_reward: torch.Tensor
    completed_flags: torch.Tensor
    failure_counts: torch.Tensor
    replacement_counts: torch.Tensor

    def clone(self) -> "SequentialState":
        payload = {}
        for item in fields(self):
            value = getattr(self, item.name)
            payload[item.name] = value.clone() if isinstance(value, torch.Tensor) else value
        return SequentialState(**payload)


def split_signature() -> dict[str, dict[str, object]]:
    return {name: asdict(spec) for name, spec in SPLITS.items()}


def auto_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cpu_generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def _rand(shape: Sequence[int], generator: torch.Generator) -> torch.Tensor:
    return torch.rand(tuple(shape), generator=generator, dtype=torch.float32)


def _randint(low: int, high: int, shape: Sequence[int], generator: torch.Generator) -> torch.Tensor:
    return torch.randint(low, high, tuple(shape), generator=generator, dtype=torch.int64)


def _normal(shape: Sequence[int], generator: torch.Generator, std: float = 1.0) -> torch.Tensor:
    return torch.randn(tuple(shape), generator=generator, dtype=torch.float32) * std


def _task_demand(task_type: int, generator: torch.Generator) -> torch.Tensor:
    demand = torch.full((CAPABILITY_DIM,), 0.10, dtype=torch.float32)
    demand[task_type] = 0.82
    demand[(task_type + 1) % CAPABILITY_DIM] = 0.32
    demand = torch.clamp(demand + _normal((CAPABILITY_DIM,), generator, std=0.03), 0.0, 1.0)
    return demand


def _build_capabilities(
    episodes: int,
    slots: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    base = 0.15 + 0.25 * _rand((episodes, slots, CAPABILITY_DIM), generator)
    specialty = _randint(0, CAPABILITY_DIM, (episodes, slots), generator)
    secondary = (specialty + 1) % CAPABILITY_DIM
    rows = torch.arange(episodes)[:, None]
    cols = torch.arange(slots)[None, :]
    caps = base
    caps[rows, cols, specialty] = 0.72 + 0.24 * _rand((episodes, slots), generator)
    caps[rows, cols, secondary] = torch.maximum(
        caps[rows, cols, secondary],
        0.30 + 0.24 * _rand((episodes, slots), generator),
    )
    reliability = 0.62 + 0.30 * _rand((episodes, slots), generator)
    return torch.clamp(caps, 0.0, 1.0), torch.clamp(reliability, 0.0, 1.0)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(values.dtype)
    denom = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (values * weights).sum(dim=1, keepdim=True) / denom


def _remaining_fraction(state: SequentialState) -> torch.Tensor:
    return torch.clamp(state.task_required - state.task_progress, min=0.0) / state.task_required.clamp_min(1e-6)


def _task_complete_mask(state: SequentialState) -> torch.Tensor:
    return state.task_mask & (state.task_progress >= state.task_required)


def _hidden_incomplete_mask(state: SequentialState) -> torch.Tensor:
    return state.task_mask & ~state.task_visible & ~_task_complete_mask(state)


def _visible_incomplete_mask(state: SequentialState) -> torch.Tensor:
    return state.task_mask & state.task_visible & ~_task_complete_mask(state)


def _build_task_base(
    state: SequentialState,
    *,
    capability_ablated: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del capability_ablated
    device = state.task_demand_true.device
    step_noise = state.observation_noise[:, state.time_index].to(device)
    visible = state.task_visible.unsqueeze(-1)
    prior = torch.full_like(state.task_demand_true, 0.25)
    observed_demand = torch.where(
        visible,
        torch.clamp(state.task_demand_true + 0.025 * step_noise, 0.0, 1.0),
        prior,
    )
    type_one_hot = F.one_hot(state.task_types.clamp_min(0), num_classes=TASK_TYPES).to(observed_demand.dtype)
    type_one_hot = type_one_hot * visible.to(observed_demand.dtype)
    priority = state.task_priority.unsqueeze(-1)
    task_base = torch.cat([observed_demand, type_one_hot, priority], dim=-1)
    remaining = _remaining_fraction(state)
    hazard_obs = torch.where(state.task_visible, state.task_hazard, torch.full_like(state.task_hazard, 0.50))
    task_extra = torch.stack(
        [
            remaining,
            torch.clamp(state.task_age / float(max(1, state.horizon)), 0.0, 1.0),
            state.task_visible.to(task_base.dtype),
            hazard_obs,
            _task_complete_mask(state).to(task_base.dtype),
            remaining * state.task_priority,
        ],
        dim=-1,
    )
    return task_base, task_extra, step_noise


def observe_state(
    state: SequentialState,
    *,
    capability_ablated: bool = False,
) -> dict[str, torch.Tensor]:
    task_base, task_extra, _ = _build_task_base(state, capability_ablated=capability_ablated)
    agent_base = state.agent_caps.clone()
    if capability_ablated:
        agent_base.zero_()
    agent_base = agent_base * state.slot_mask.unsqueeze(-1).to(agent_base.dtype)
    agent_extra = torch.stack(
        [
            state.agent_energy,
            state.agent_reliability,
            state.agent_familiarity,
            state.agent_active.to(agent_base.dtype),
            state.agent_is_new.to(agent_base.dtype),
        ],
        dim=-1,
    )
    active = state.agent_active
    executable_tasks = _visible_incomplete_mask(state)
    action_mask = torch.zeros(
        state.slot_mask.shape + (ACTION_DIM,),
        dtype=torch.bool,
        device=state.agent_caps.device,
    )
    action_mask[:, :, :MAX_TASKS] = active[:, :, None] & executable_tasks[:, None, :]
    action_mask[:, :, ACTION_SCAN] = active
    action_mask[:, :, ACTION_STABILIZE] = active
    action_mask[:, :, ACTION_IDLE] = active
    return {
        "agent_base": agent_base,
        "agent_extra": agent_extra,
        "task_base": task_base,
        "task_extra": task_extra,
        "slot_mask": state.slot_mask,
        "task_mask": state.task_mask,
        "action_mask": action_mask,
        "active_mask": active,
    }


def reset_sequential_state(
    episodes: int,
    split: str,
    seed: int,
    device: torch.device,
) -> SequentialState:
    spec = SPLITS[split]
    generator = _cpu_generator(seed)
    n_agents = _randint(spec.agent_range[0], spec.agent_range[1] + 1, (episodes,), generator)
    program_indices = _randint(0, len(spec.programs), (episodes,), generator)
    slot_mask = torch.arange(MAX_AGENTS)[None, :] < n_agents[:, None]
    task_mask = torch.zeros((episodes, MAX_TASKS), dtype=torch.bool)
    task_types = torch.full((episodes, MAX_TASKS), -1, dtype=torch.int64)
    task_demand_true = torch.zeros((episodes, MAX_TASKS, CAPABILITY_DIM), dtype=torch.float32)
    task_priority = torch.zeros((episodes, MAX_TASKS), dtype=torch.float32)
    task_required = torch.zeros((episodes, MAX_TASKS), dtype=torch.float32)
    task_hazard = torch.zeros((episodes, MAX_TASKS), dtype=torch.float32)
    task_visible = torch.zeros((episodes, MAX_TASKS), dtype=torch.bool)
    for episode_index in range(episodes):
        program = spec.programs[int(program_indices[episode_index])]
        task_count = min(len(program), MAX_TASKS)
        task_mask[episode_index, :task_count] = True
        for task_index, task_type in enumerate(program[:task_count]):
            task_types[episode_index, task_index] = task_type
            task_demand_true[episode_index, task_index] = _task_demand(task_type, generator)
            priority = 0.72 + 0.58 * float(_rand((1,), generator).item())
            task_priority[episode_index, task_index] = priority
            task_required[episode_index, task_index] = 1.45 + 1.10 * priority + 0.35 * float(_rand((1,), generator).item())
            task_hazard[episode_index, task_index] = 0.12 + 0.75 * float(_rand((1,), generator).item())
            task_visible[episode_index, task_index] = bool(float(_rand((1,), generator).item()) > spec.hidden_probability)
        if not task_visible[episode_index, :task_count].any():
            task_visible[episode_index, 0] = True
    agent_caps, agent_reliability = _build_capabilities(episodes, MAX_AGENTS, generator)
    reserve_caps, reserve_reliability = _build_capabilities(episodes * MAX_AGENTS, spec.horizon, generator)
    reserve_caps = reserve_caps.view(episodes, MAX_AGENTS, spec.horizon, CAPABILITY_DIM)
    reserve_reliability = reserve_reliability.view(episodes, MAX_AGENTS, spec.horizon)
    state = SequentialState(
        split=split,
        horizon=spec.horizon,
        time_index=0,
        slot_mask=slot_mask.to(device),
        task_mask=task_mask.to(device),
        agent_caps=agent_caps.to(device),
        agent_energy=torch.where(slot_mask, torch.ones_like(slot_mask, dtype=torch.float32), torch.zeros_like(slot_mask, dtype=torch.float32)).to(device),
        agent_reliability=agent_reliability.to(device),
        agent_familiarity=torch.where(slot_mask, torch.ones_like(slot_mask, dtype=torch.float32), torch.zeros_like(slot_mask, dtype=torch.float32)).to(device),
        agent_active=slot_mask.to(device),
        agent_is_new=torch.zeros((episodes, MAX_AGENTS), dtype=torch.bool, device=device),
        replacement_pending=torch.zeros((episodes, MAX_AGENTS), dtype=torch.bool, device=device),
        replacement_cooldown=torch.zeros((episodes, MAX_AGENTS), dtype=torch.int64, device=device),
        reserve_caps=reserve_caps.to(device),
        reserve_reliability=reserve_reliability.to(device),
        reserve_index=torch.zeros((episodes, MAX_AGENTS), dtype=torch.int64, device=device),
        task_demand_true=task_demand_true.to(device),
        task_priority=task_priority.to(device),
        task_required=task_required.to(device),
        task_progress=torch.zeros((episodes, MAX_TASKS), dtype=torch.float32, device=device),
        task_hazard=task_hazard.to(device),
        task_visible=task_visible.to(device),
        task_types=task_types.to(device),
        task_age=torch.zeros((episodes, MAX_TASKS), dtype=torch.float32, device=device),
        failure_draws=_rand((episodes, spec.horizon, MAX_AGENTS), generator).to(device),
        observation_noise=_normal((episodes, spec.horizon, MAX_TASKS, CAPABILITY_DIM), generator, std=1.0).to(device),
        cumulative_reward=torch.zeros((episodes,), dtype=torch.float32, device=device),
        completed_flags=torch.zeros((episodes, MAX_TASKS), dtype=torch.bool, device=device),
        failure_counts=torch.zeros((episodes,), dtype=torch.float32, device=device),
        replacement_counts=torch.zeros((episodes,), dtype=torch.float32, device=device),
    )
    return state


def oracle_actions(state: SequentialState) -> torch.Tensor:
    obs = observe_state(state)
    visible_tasks = _visible_incomplete_mask(state)
    actions = torch.full(
        state.agent_active.shape,
        ACTION_IDLE,
        dtype=torch.int64,
        device=state.agent_caps.device,
    )
    labels = torch.full_like(actions, IGNORE_INDEX)
    labels[state.agent_active] = ACTION_IDLE
    if not state.agent_active.any():
        return labels
    demand = state.task_demand_true
    fit = torch.einsum("bac,btc->bat", state.agent_caps, demand)
    specialization = 0.25 * torch.minimum(state.agent_caps[:, :, None, :], demand[:, None, :, :]).sum(dim=-1)
    utility = (fit + specialization) * state.task_priority[:, None, :] * _remaining_fraction(state)[:, None, :]
    utility = utility * (0.55 + 0.45 * state.agent_energy[:, :, None])
    utility = utility - 0.18 * state.task_hazard[:, None, :]
    utility = utility.masked_fill(~visible_tasks[:, None, :], -1e9)
    utility = utility.masked_fill(~state.agent_active[:, :, None], -1e9)
    hidden_exists = _hidden_incomplete_mask(state).any(dim=1)
    scan_score = 0.40 * state.agent_caps[:, :, 3] + 0.30 * state.agent_reliability + 0.15 * state.agent_energy
    scan_score = scan_score.masked_fill(~state.agent_active, -1e9)
    low_energy = state.agent_energy < 0.36
    stabilize_score = 0.80 * (1.0 - state.agent_energy) + 0.25 * (0.80 - state.agent_reliability).clamp_min(0.0)
    stabilize_score = stabilize_score.masked_fill(~state.agent_active, -1e9)
    best_task_score = utility.max(dim=2).values
    stabilize_mask = low_energy & (stabilize_score > best_task_score)
    labels[state.agent_active] = ACTION_IDLE
    labels[stabilize_mask] = ACTION_STABILIZE
    assigned_agents = stabilize_mask.clone()
    if hidden_exists.any():
        scanner_index = scan_score.argmax(dim=1)
        can_scan = hidden_exists & (state.agent_active.sum(dim=1) > visible_tasks.sum(dim=1))
        batch_index = torch.arange(state.agent_active.shape[0], device=state.agent_caps.device)
        chosen = can_scan & state.agent_active[batch_index, scanner_index] & ~assigned_agents[batch_index, scanner_index]
        if chosen.any():
            labels[batch_index[chosen], scanner_index[chosen]] = ACTION_SCAN
            assigned_agents[batch_index[chosen], scanner_index[chosen]] = True
    assigned_tasks = torch.zeros_like(visible_tasks)
    for _ in range(MAX_TASKS):
        scores = utility.masked_fill(assigned_agents[:, :, None], -1e9)
        scores = scores.masked_fill(assigned_tasks[:, None, :], -1e9)
        flat_scores = scores.flatten(1)
        best_score, flat_index = flat_scores.max(dim=1)
        use = best_score > 0.20
        if not use.any():
            break
        batch_index = torch.arange(state.agent_active.shape[0], device=state.agent_caps.device)[use]
        chosen_flat = flat_index[use]
        agent_index = torch.div(chosen_flat, MAX_TASKS, rounding_mode="floor")
        task_index = chosen_flat % MAX_TASKS
        labels[batch_index, agent_index] = task_index
        assigned_agents[batch_index, agent_index] = True
        assigned_tasks[batch_index, task_index] = True
    return labels


def _gather_task_value(values: torch.Tensor, actions: torch.Tensor, default: float = 0.0) -> torch.Tensor:
    safe_index = actions.clamp(0, MAX_TASKS - 1)
    gathered = values.gather(1, safe_index)
    task_selected = actions < MAX_TASKS
    return torch.where(task_selected, gathered, torch.full_like(gathered, default))


def step_state(state: SequentialState, actions: torch.Tensor) -> SequentialState:
    next_state = state.clone()
    if state.time_index >= state.horizon:
        return next_state
    task_complete_before = _task_complete_mask(state)
    visible_incomplete = _visible_incomplete_mask(state)
    actions = torch.where(state.agent_active, actions.clamp_min(0), torch.full_like(actions, ACTION_IDLE))
    invalid_task = (actions < MAX_TASKS) & ~visible_incomplete.gather(1, actions.clamp(0, MAX_TASKS - 1))
    actions = torch.where(invalid_task, torch.full_like(actions, ACTION_IDLE), actions)
    execute_mask = (actions < MAX_TASKS) & state.agent_active
    scan_mask = (actions == ACTION_SCAN) & state.agent_active
    stabilize_mask = (actions == ACTION_STABILIZE) & state.agent_active
    idle_mask = (actions == ACTION_IDLE) & state.agent_active

    target_demand = state.task_demand_true.gather(
        1,
        actions.clamp(0, MAX_TASKS - 1).unsqueeze(-1).expand(-1, -1, CAPABILITY_DIM),
    )
    raw_fit = (state.agent_caps * target_demand).sum(dim=-1)
    specialization = 0.30 * torch.minimum(state.agent_caps, target_demand).sum(dim=-1)
    agent_contrib = (raw_fit + specialization) * (0.55 + 0.45 * state.agent_energy) * (0.60 + 0.40 * state.agent_familiarity)
    agent_contrib = agent_contrib * execute_mask.to(agent_contrib.dtype)

    progress_delta = torch.zeros_like(state.task_progress)
    assignment_count = torch.zeros_like(state.task_progress)
    for task_index in range(MAX_TASKS):
        assigned = execute_mask & (actions == task_index)
        task_total = agent_contrib.masked_fill(~assigned, 0.0).sum(dim=1)
        count = assigned.sum(dim=1).to(task_total.dtype)
        progress_delta[:, task_index] = (task_total - 0.15 * (count - 1.0).clamp_min(0.0).pow(2)).clamp_min(0.0)
        assignment_count[:, task_index] = count
    next_state.task_progress = next_state.task_progress + progress_delta
    next_state.task_age = next_state.task_age + (~task_complete_before & next_state.task_mask).to(next_state.task_age.dtype)
    complete_after = _task_complete_mask(next_state)
    newly_completed = complete_after & ~task_complete_before
    next_state.completed_flags |= newly_completed

    num_scanners = scan_mask.sum(dim=1)
    hidden_mask = _hidden_incomplete_mask(next_state)
    hidden_score = torch.where(
        hidden_mask,
        next_state.task_priority * _remaining_fraction(next_state) + 0.30 * next_state.task_hazard,
        torch.full_like(next_state.task_priority, -1e9),
    )
    top_values, top_indices = hidden_score.topk(k=MAX_TASKS, dim=1)
    reveal_rank_mask = torch.arange(MAX_TASKS, device=state.agent_caps.device)[None, :] < num_scanners[:, None]
    reveal_rank_mask = reveal_rank_mask & (top_values > -1e8)
    reveals = torch.zeros_like(hidden_mask)
    reveals.scatter_(1, top_indices, reveal_rank_mask)
    next_state.task_visible = next_state.task_visible | reveals

    next_state.agent_energy = torch.clamp(
        next_state.agent_energy
        - execute_mask.to(next_state.agent_energy.dtype) * (0.18 + 0.12 * _gather_task_value(next_state.task_hazard, actions))
        - scan_mask.to(next_state.agent_energy.dtype) * 0.08
        + stabilize_mask.to(next_state.agent_energy.dtype) * 0.22
        + idle_mask.to(next_state.agent_energy.dtype) * 0.06,
        0.0,
        1.0,
    )
    next_state.agent_reliability = torch.clamp(
        next_state.agent_reliability
        - execute_mask.to(next_state.agent_reliability.dtype) * (0.03 + 0.04 * _gather_task_value(next_state.task_hazard, actions))
        + stabilize_mask.to(next_state.agent_reliability.dtype) * 0.05,
        0.0,
        1.0,
    )
    next_state.agent_familiarity = torch.where(
        next_state.agent_active,
        torch.clamp(next_state.agent_familiarity + 0.08, 0.0, 1.0),
        next_state.agent_familiarity,
    )
    next_state.agent_is_new &= ~execute_mask

    fail_risk = (
        SPLITS[state.split].failure_bias
        + execute_mask.to(next_state.agent_energy.dtype)
        * (
            0.05
            + 0.26 * _gather_task_value(next_state.task_hazard, actions)
            + 0.18 * (1.0 - next_state.agent_energy)
            + 0.10 * (0.85 - next_state.agent_reliability).clamp_min(0.0)
            + 0.14 * (0.90 - raw_fit).clamp_min(0.0)
        )
    )
    fail_risk = torch.clamp(fail_risk, 0.0, 0.90)
    failure_draw = next_state.failure_draws[:, state.time_index]
    failed = next_state.agent_active & execute_mask & (failure_draw < fail_risk)
    next_state.failure_counts = next_state.failure_counts + failed.sum(dim=1).to(next_state.failure_counts.dtype)
    next_state.agent_active = next_state.agent_active & ~failed
    next_state.replacement_pending = next_state.replacement_pending | failed
    next_state.replacement_cooldown = torch.where(
        failed,
        torch.ones_like(next_state.replacement_cooldown),
        next_state.replacement_cooldown,
    )
    next_state.agent_energy = torch.where(failed, torch.zeros_like(next_state.agent_energy), next_state.agent_energy)
    next_state.agent_familiarity = torch.where(failed, torch.zeros_like(next_state.agent_familiarity), next_state.agent_familiarity)
    next_state.agent_is_new = torch.where(failed, torch.zeros_like(next_state.agent_is_new), next_state.agent_is_new)

    cooling = next_state.replacement_pending & ~next_state.agent_active & (next_state.replacement_cooldown > 0)
    next_state.replacement_cooldown = torch.where(
        cooling,
        next_state.replacement_cooldown - 1,
        next_state.replacement_cooldown,
    )
    activate = next_state.replacement_pending & ~next_state.agent_active & (next_state.replacement_cooldown == 0)
    if activate.any():
        batch_index, agent_index = activate.nonzero(as_tuple=True)
        reserve_index = next_state.reserve_index[batch_index, agent_index].clamp_max(next_state.reserve_caps.shape[2] - 1)
        next_state.agent_caps[batch_index, agent_index] = next_state.reserve_caps[batch_index, agent_index, reserve_index]
        next_state.agent_reliability[batch_index, agent_index] = next_state.reserve_reliability[batch_index, agent_index, reserve_index]
        next_state.agent_energy[batch_index, agent_index] = 0.76
        next_state.agent_familiarity[batch_index, agent_index] = 0.55
        next_state.agent_active[batch_index, agent_index] = True
        next_state.agent_is_new[batch_index, agent_index] = True
        next_state.replacement_pending[batch_index, agent_index] = False
        next_state.reserve_index[batch_index, agent_index] = reserve_index + 1
        next_state.replacement_counts[batch_index] = next_state.replacement_counts[batch_index] + 1.0

    completion_bonus = (newly_completed.to(next_state.task_priority.dtype) * next_state.task_priority).sum(dim=1) * 1.35
    progress_bonus = (progress_delta * next_state.task_priority).sum(dim=1) * 0.22
    failure_penalty = failed.sum(dim=1).to(next_state.task_priority.dtype) * 0.75
    aging_penalty = ((_remaining_fraction(next_state) * next_state.task_priority) * (~complete_after & next_state.task_mask).to(next_state.task_priority.dtype)).sum(dim=1) * 0.05
    step_reward = completion_bonus + progress_bonus - failure_penalty - aging_penalty
    next_state.cumulative_reward = next_state.cumulative_reward + step_reward
    next_state.time_index = state.time_index + 1
    if next_state.time_index >= next_state.horizon:
        terminal_penalty = ((_remaining_fraction(next_state) * next_state.task_priority) * next_state.task_mask.to(next_state.task_priority.dtype)).sum(dim=1) * 0.60
        next_state.cumulative_reward = next_state.cumulative_reward - terminal_penalty
    return next_state


def generate_sequential_dataset(
    episodes: int,
    split: str,
    seed: int,
    device: torch.device,
    *,
    capability_ablated: bool = False,
) -> dict[str, torch.Tensor]:
    state = reset_sequential_state(episodes, split, seed, device)
    agent_base_steps = []
    agent_extra_steps = []
    task_base_steps = []
    task_extra_steps = []
    slot_mask_steps = []
    task_mask_steps = []
    action_mask_steps = []
    labels_steps = []
    for _ in range(state.horizon):
        obs = observe_state(state, capability_ablated=capability_ablated)
        labels = oracle_actions(state)
        labels = torch.where(obs["active_mask"], labels, torch.full_like(labels, IGNORE_INDEX))
        agent_base_steps.append(obs["agent_base"].cpu())
        agent_extra_steps.append(obs["agent_extra"].cpu())
        task_base_steps.append(obs["task_base"].cpu())
        task_extra_steps.append(obs["task_extra"].cpu())
        slot_mask_steps.append(obs["slot_mask"].cpu())
        task_mask_steps.append(obs["task_mask"].cpu())
        action_mask_steps.append(obs["action_mask"].cpu())
        labels_steps.append(labels.cpu())
        state = step_state(state, labels.clamp_min(0))
    return {
        "agent_base": torch.stack(agent_base_steps, dim=1),
        "agent_extra": torch.stack(agent_extra_steps, dim=1),
        "task_base": torch.stack(task_base_steps, dim=1),
        "task_extra": torch.stack(task_extra_steps, dim=1),
        "slot_mask": torch.stack(slot_mask_steps, dim=1),
        "task_mask": torch.stack(task_mask_steps, dim=1),
        "action_mask": torch.stack(action_mask_steps, dim=1),
        "labels": torch.stack(labels_steps, dim=1),
        "episode_return": state.cumulative_reward.detach().cpu(),
        "task_completion": state.completed_flags.float().sum(dim=1).cpu() / state.task_mask.float().sum(dim=1).clamp_min(1.0).cpu(),
        "failure_count": state.failure_counts.detach().cpu(),
        "replacement_count": state.replacement_counts.detach().cpu(),
    }


def _move_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def _iterate_minibatches(dataset: Mapping[str, torch.Tensor], batch_size: int, seed: int) -> Iterable[dict[str, torch.Tensor]]:
    generator = np.random.default_rng(seed)
    indices = np.arange(dataset["labels"].shape[0])
    generator.shuffle(indices)
    for start in range(0, len(indices), batch_size):
        batch_index = indices[start : start + batch_size]
        yield {key: value[batch_index] for key, value in dataset.items()}


def _cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.flatten(0, 2), labels.flatten(), ignore_index=IGNORE_INDEX)


class SequentialTransferPolicy(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.agent_encoder = nn.Sequential(nn.Linear(CAPABILITY_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.task_encoder = nn.Sequential(nn.Linear(TASK_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.agent_extra_encoder = nn.Sequential(nn.Linear(AGENT_EXTRA_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.task_extra_encoder = nn.Sequential(nn.Linear(TASK_EXTRA_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.type_embedding = nn.Parameter(torch.randn(2, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.temporal_input = nn.Linear(hidden * 2, hidden)
        self.temporal = nn.GRUCell(hidden, hidden)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, ACTION_DIM),
        )

    def load_backbone_from_source(self, source_state: Mapping[str, torch.Tensor]) -> list[str]:
        prefixes = ("agent_encoder.", "task_encoder.", "type_embedding", "encoder.")
        own_state = self.state_dict()
        loaded = []
        for key, value in source_state.items():
            if not any(key == prefix.rstrip(".") or key.startswith(prefix) for prefix in prefixes):
                continue
            if key in own_state and own_state[key].shape == value.shape:
                own_state[key].copy_(value)
                loaded.append(key)
        return loaded

    def freeze_backbone(self) -> None:
        for name, parameter in self.named_parameters():
            if name.startswith("agent_encoder.") or name.startswith("task_encoder.") or name.startswith("encoder.") or name == "type_embedding":
                parameter.requires_grad = False

    def forward_step(
        self,
        agent_base: torch.Tensor,
        agent_extra: torch.Tensor,
        task_base: torch.Tensor,
        task_extra: torch.Tensor,
        slot_mask: torch.Tensor,
        task_mask: torch.Tensor,
        action_mask: torch.Tensor,
        hidden_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        agent_tokens = self.agent_encoder(agent_base) + self.agent_extra_encoder(agent_extra) + self.type_embedding[0]
        task_tokens = self.task_encoder(task_base) + self.task_extra_encoder(task_extra) + self.type_embedding[1]
        tokens = torch.cat([agent_tokens, task_tokens], dim=1)
        valid = torch.cat([slot_mask, task_mask], dim=1)
        encoded = self.encoder(tokens, src_key_padding_mask=~valid)
        agent_encoded = encoded[:, :MAX_AGENTS]
        task_encoded = encoded[:, MAX_AGENTS:]
        pooled_tasks = _masked_mean(task_encoded, task_mask)
        temporal_input = self.temporal_input(torch.cat([agent_encoded, pooled_tasks.expand(-1, MAX_AGENTS, -1)], dim=-1))
        if hidden_state is None:
            hidden_state = torch.zeros_like(temporal_input)
        flat_hidden = self.temporal(
            temporal_input.reshape(-1, self.hidden),
            hidden_state.reshape(-1, self.hidden),
        ).view_as(temporal_input)
        logits = self.policy_head(torch.cat([flat_hidden, pooled_tasks.expand(-1, MAX_AGENTS, -1)], dim=-1))
        logits = logits.masked_fill(~action_mask, -1e9)
        return logits, flat_hidden

    def forward_sequence(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        hidden = None
        logits = []
        horizon = batch["labels"].shape[1]
        for step_index in range(horizon):
            step_logits, hidden = self.forward_step(
                batch["agent_base"][:, step_index],
                batch["agent_extra"][:, step_index],
                batch["task_base"][:, step_index],
                batch["task_extra"][:, step_index],
                batch["slot_mask"][:, step_index],
                batch["task_mask"][:, step_index],
                batch["action_mask"][:, step_index],
                hidden,
            )
            logits.append(step_logits)
        return torch.stack(logits, dim=1)


def pretrain_source_model(
    seed: int,
    device: torch.device,
    config: SourcePretrainConfig,
    *,
    source_method: str = "transport_set",
) -> tuple[nn.Module, dict[str, object]]:
    train_examples = generate_examples(
        config.train_examples,
        seed * 100 + 1,
        "train",
        include_type_one_hot=False,
    )
    validation_examples = generate_examples(
        config.validation_examples,
        seed * 100 + 2,
        "iid",
        include_type_one_hot=False,
    )
    model = build_model(source_method, config.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    for epoch in range(config.epochs):
        rng = np.random.default_rng(seed + epoch)
        indices = rng.permutation(len(train_examples))
        for start in range(0, len(indices), config.batch_size):
            rows = [train_examples[int(index)] for index in indices[start : start + config.batch_size]]
            batch = {
                key: torch.as_tensor(value, device=device)
                for key, value in pad_batch(rows).items()
                if key != "oracle_utility"
            }
            logits = model(batch["agents"], batch["tasks"], batch["agent_mask"], batch["task_mask"])
            loss = F.cross_entropy(logits.flatten(0, 1), batch["labels"].flatten(), ignore_index=IGNORE_INDEX)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    with torch.no_grad():
        validation_batch = {
            key: torch.as_tensor(value, device=device)
            for key, value in pad_batch(validation_examples).items()
            if key != "oracle_utility"
        }
        logits = model(
            validation_batch["agents"],
            validation_batch["tasks"],
            validation_batch["agent_mask"],
            validation_batch["task_mask"],
        )
        predictions = logits.argmax(dim=-1)
        valid = validation_batch["labels"] != IGNORE_INDEX
        accuracy = (
            (predictions[valid] == validation_batch["labels"][valid]).float().mean().item()
            if valid.any()
            else 0.0
        )
        loss = F.cross_entropy(
            logits.flatten(0, 1),
            validation_batch["labels"].flatten(),
            ignore_index=IGNORE_INDEX,
        ).item()
    return model, {
        "source_method": source_method,
        "validation_action_accuracy": float(accuracy),
        "validation_loss": float(loss),
    }


def build_sequential_policy(
    method: str,
    hidden: int,
    source_model: nn.Module | None = None,
) -> tuple[SequentialTransferPolicy, dict[str, object]]:
    policy = SequentialTransferPolicy(hidden)
    metadata: dict[str, object] = {"method": method, "loaded_backbone_keys": []}
    source_method = TRANSFER_SOURCE_BY_METHOD.get(method)
    if source_method is not None:
        if source_model is None:
            raise ValueError(f"{method} requires a source model")
        transfer_mode = method.removeprefix("set_")
        source_state = source_model.state_dict()
        if transfer_mode == "transfer_shuffled":
            source_state = {
                key: (
                    value.flatten()[
                        torch.randperm(
                            value.numel(),
                            generator=torch.Generator(device="cpu").manual_seed(
                                sum(key.encode("utf-8")) + value.numel()
                            ),
                        ).to(value.device)
                    ].view_as(value)
                    if value.numel() > 1
                    else value
                )
                for key, value in source_state.items()
            }
        loaded = policy.load_backbone_from_source(source_state)
        metadata["loaded_backbone_keys"] = loaded
        metadata["source_method"] = source_method
        metadata["transfer_mode"] = transfer_mode
        if transfer_mode == "transfer_frozen":
            policy.freeze_backbone()
            metadata["frozen_backbone"] = True
        else:
            metadata["frozen_backbone"] = False
        metadata["shuffled_source_control"] = transfer_mode == "transfer_shuffled"
    elif method in {"scratch", "capability_ablated"}:
        metadata["frozen_backbone"] = False
    else:
        raise ValueError(f"unknown sequential method: {method}")
    return policy, metadata


def evaluate_sequence_dataset(
    policy: SequentialTransferPolicy,
    dataset: Mapping[str, torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    policy.eval()
    batch = _move_batch(dataset, device)
    with torch.no_grad():
        logits = policy.forward_sequence(batch)
        loss = _cross_entropy(logits, batch["labels"]).item()
        predictions = logits.argmax(dim=-1)
        valid = batch["labels"] != IGNORE_INDEX
        accuracy = (
            (predictions[valid] == batch["labels"][valid]).float().mean().item()
            if valid.any()
            else 0.0
        )
    return {
        "action_accuracy": float(accuracy),
        "loss": float(loss),
        "episode_return": float(dataset["episode_return"].mean().item()),
        "task_completion": float(dataset["task_completion"].mean().item()),
        "failure_count": float(dataset["failure_count"].mean().item()),
        "replacement_count": float(dataset["replacement_count"].mean().item()),
    }


def train_sequential_policy(
    policy: SequentialTransferPolicy,
    train_dataset: Mapping[str, torch.Tensor],
    eval_datasets: Mapping[str, Mapping[str, torch.Tensor]],
    device: torch.device,
    config: SequentialTrainConfig,
    seed: int,
) -> tuple[SequentialTransferPolicy, dict[str, dict[str, float]]]:
    policy.to(device)
    parameters = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    for epoch in range(config.epochs):
        policy.train()
        for batch in _iterate_minibatches(train_dataset, config.batch_size, seed + epoch):
            batch_device = _move_batch(batch, device)
            logits = policy.forward_sequence(batch_device)
            loss = _cross_entropy(logits, batch_device["labels"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
    metrics = {name: evaluate_sequence_dataset(policy, dataset, device) for name, dataset in eval_datasets.items()}
    return policy, metrics


def rollout_policy(
    policy: SequentialTransferPolicy,
    split: str,
    episodes: int,
    seed: int,
    device: torch.device,
    *,
    capability_ablated: bool = False,
) -> dict[str, float]:
    policy.eval()
    state = reset_sequential_state(episodes, split, seed, device)
    oracle_state = state.clone()
    correct = 0.0
    total = 0.0
    hidden = None
    with torch.no_grad():
        for _ in range(state.horizon):
            obs = observe_state(state, capability_ablated=capability_ablated)
            expert = oracle_actions(state)
            logits, hidden = policy.forward_step(
                obs["agent_base"],
                obs["agent_extra"],
                obs["task_base"],
                obs["task_extra"],
                obs["slot_mask"],
                obs["task_mask"],
                obs["action_mask"],
                hidden,
            )
            actions = logits.argmax(dim=-1)
            valid = expert != IGNORE_INDEX
            correct += float((actions[valid] == expert[valid]).sum().item())
            total += float(valid.sum().item())
            state = step_state(state, actions)

            oracle_actions_step = oracle_actions(oracle_state)
            oracle_state = step_state(oracle_state, oracle_actions_step.clamp_min(0))
    policy_return = state.cumulative_reward.mean()
    oracle_return = oracle_state.cumulative_reward.mean()
    normalized = policy_return / oracle_return.abs().clamp_min(1e-6)
    completion = state.completed_flags.float().sum(dim=1) / state.task_mask.float().sum(dim=1).clamp_min(1.0)
    return {
        "action_accuracy": float(correct / max(total, 1.0)),
        "episode_return": float(policy_return.item()),
        "oracle_return": float(oracle_return.item()),
        "normalized_return": float(normalized.item()),
        "task_completion": float(completion.mean().item()),
        "failure_count": float(state.failure_counts.mean().item()),
        "replacement_count": float(state.replacement_counts.mean().item()),
    }


def method_capability_ablated(method: str) -> bool:
    return method == "capability_ablated"


def make_datasets(
    seed: int,
    device: torch.device,
    config: SequentialTrainConfig,
) -> dict[str, Mapping[str, torch.Tensor]]:
    train_data = generate_sequential_dataset(
        config.train_episodes,
        TRAIN_SPLIT.name,
        seed * 1000 + 11,
        device,
    )
    train_eval = generate_sequential_dataset(
        config.eval_episodes,
        TRAIN_SPLIT.name,
        seed * 1000 + 12,
        device,
    )
    heldout_eval = generate_sequential_dataset(
        config.eval_episodes,
        HELDOUT_SPLIT.name,
        seed * 1000 + 13,
        device,
    )
    return {
        "train": train_data,
        "eval_train": train_eval,
        "eval_heldout": heldout_eval,
    }


def run_single_seed(
    seed: int,
    methods: Sequence[str],
    device: torch.device,
    source_config: SourcePretrainConfig,
    sequential_config: SequentialTrainConfig,
) -> list[dict[str, object]]:
    source_cache: dict[str, tuple[nn.Module, dict[str, object]]] = {}

    def source_for_method(method: str) -> tuple[nn.Module | None, dict[str, object]]:
        source_method = TRANSFER_SOURCE_BY_METHOD.get(method)
        if source_method is None:
            return None, {}
        if source_method not in source_cache:
            source_cache[source_method] = pretrain_source_model(
                seed,
                device,
                source_config,
                source_method=source_method,
            )
        return source_cache[source_method]

    datasets = make_datasets(seed, device, sequential_config)
    results = []
    for method in methods:
        capability_ablated = method_capability_ablated(method)
        train_dataset = (
            generate_sequential_dataset(
                sequential_config.train_episodes,
                TRAIN_SPLIT.name,
                seed * 1000 + 11,
                device,
                capability_ablated=True,
            )
            if capability_ablated
            else datasets["train"]
        )
        eval_datasets = {
            "train": (
                generate_sequential_dataset(
                    sequential_config.eval_episodes,
                    TRAIN_SPLIT.name,
                    seed * 1000 + 12,
                    device,
                    capability_ablated=True,
                )
                if capability_ablated
                else datasets["eval_train"]
            ),
            "heldout": (
                generate_sequential_dataset(
                    sequential_config.eval_episodes,
                    HELDOUT_SPLIT.name,
                    seed * 1000 + 13,
                    device,
                    capability_ablated=True,
                )
                if capability_ablated
                else datasets["eval_heldout"]
            ),
        }
        source_model, source_metrics = source_for_method(method)
        policy, metadata = build_sequential_policy(method, sequential_config.hidden, source_model)
        policy, offline_metrics = train_sequential_policy(
            policy,
            train_dataset,
            eval_datasets,
            device,
            sequential_config,
            seed,
        )
        rollout_metrics = {
            "train": rollout_policy(
                policy,
                TRAIN_SPLIT.name,
                sequential_config.eval_episodes,
                seed * 1000 + 101,
                device,
                capability_ablated=capability_ablated,
            ),
            "heldout": rollout_policy(
                policy,
                HELDOUT_SPLIT.name,
                sequential_config.eval_episodes,
                seed * 1000 + 102,
                device,
                capability_ablated=capability_ablated,
            ),
        }
        results.append(
            {
                "seed": seed,
                "method": method,
                "source_pretrain": source_metrics,
                "train_split_seed": seed * 1000 + 11,
                "heldout_split_seed": seed * 1000 + 13,
                "offline_eval": offline_metrics,
                "rollout_eval": rollout_metrics,
                "parameter_count": int(sum(parameter.numel() for parameter in policy.parameters())),
                "trainable_parameter_count": int(
                    sum(parameter.numel() for parameter in policy.parameters() if parameter.requires_grad)
                ),
                "metadata": metadata,
            }
        )
    return results


def summarize_results(results: Sequence[Mapping[str, object]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for row in results:
        grouped.setdefault(str(row["method"]), []).append(row)
    for method, rows in grouped.items():
        heldout = [float(row["rollout_eval"]["heldout"]["normalized_return"]) for row in rows]  # type: ignore[index]
        train = [float(row["rollout_eval"]["train"]["normalized_return"]) for row in rows]  # type: ignore[index]
        summary[method] = {
            "mean_train_normalized_return": float(np.mean(train)),
            "mean_heldout_normalized_return": float(np.mean(heldout)),
            "std_heldout_normalized_return": float(np.std(heldout)),
        }
    return summary


def quick_source_config() -> SourcePretrainConfig:
    return SourcePretrainConfig(
        hidden=48,
        train_examples=256,
        validation_examples=64,
        batch_size=64,
        epochs=4,
        learning_rate=3e-3,
    )


def quick_sequential_config() -> SequentialTrainConfig:
    return SequentialTrainConfig(
        hidden=48,
        train_episodes=64,
        eval_episodes=24,
        batch_size=16,
        epochs=4,
        learning_rate=3e-3,
    )
