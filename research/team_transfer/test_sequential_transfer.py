import json
from pathlib import Path

import torch

from research.team_transfer.models import TransportSetPolicy, build_model
from research.team_transfer.run_sequential_transfer import METHODS
from research.team_transfer.sequential_benchmark import (
    ACTION_DIM,
    DEFAULT_SEEDS,
    HELDOUT_SPLIT,
    TRAIN_SPLIT,
    SequentialTransferPolicy,
    auto_device,
    build_sequential_policy,
    generate_sequential_dataset,
    observe_state,
    oracle_actions,
    quick_sequential_config,
    quick_source_config,
    reset_sequential_state,
    run_single_seed,
)


def test_train_and_heldout_programs_do_not_overlap() -> None:
    assert set(TRAIN_SPLIT.programs).isdisjoint(set(HELDOUT_SPLIT.programs))


def test_vectorized_environment_contract() -> None:
    device = auto_device("cpu")
    state = reset_sequential_state(episodes=4, split=TRAIN_SPLIT.name, seed=11, device=device)
    obs = observe_state(state)
    labels = oracle_actions(state)
    assert obs["agent_base"].shape == (4, 8, 4)
    assert obs["task_base"].shape[2] == 9
    assert obs["action_mask"].shape == (4, 8, ACTION_DIM)
    assert labels.shape == (4, 8)
    assert torch.all((labels == -100) | ((labels >= 0) & (labels < ACTION_DIM)))


def test_rollout_normalization_does_not_explode_on_mixed_sign_returns() -> None:
    device = auto_device("cpu")
    policy = SequentialTransferPolicy(hidden=16).to(device)
    from research.team_transfer.sequential_benchmark import rollout_policy

    metrics = rollout_policy(policy, TRAIN_SPLIT.name, 8, 123, device)
    assert abs(metrics["normalized_return"]) < 1_000


def test_transfer_loader_copies_backbone_and_freezes() -> None:
    source = TransportSetPolicy(hidden=48)
    target = SequentialTransferPolicy(hidden=48)
    loaded = target.load_backbone_from_source(source.state_dict())
    assert "agent_encoder.0.weight" in loaded
    assert torch.equal(target.agent_encoder[0].weight, source.agent_encoder[0].weight)
    target.freeze_backbone()
    assert target.agent_encoder[0].weight.requires_grad is False
    assert target.task_encoder[0].weight.requires_grad is False
    assert target.policy_head[0].weight.requires_grad is True


def test_shuffled_transfer_is_marked_as_destructive_control() -> None:
    source = TransportSetPolicy(hidden=48)
    target, metadata = __import__(
        "research.team_transfer.sequential_benchmark",
        fromlist=["build_sequential_policy"],
    ).build_sequential_policy("transfer_shuffled", hidden=48, source_model=source)
    assert metadata["shuffled_source_control"] is True
    assert metadata["loaded_backbone_keys"]
    assert not torch.equal(target.agent_encoder[0].weight, source.agent_encoder[0].weight)


def test_set_transfer_loader_uses_same_architecture_source() -> None:
    source = build_model("set_transformer", hidden=48)
    target, metadata = build_sequential_policy("set_transfer_frozen", hidden=48, source_model=source)
    assert metadata["source_method"] == "set_transformer"
    assert metadata["transfer_mode"] == "transfer_frozen"
    assert "agent_encoder.0.weight" in metadata["loaded_backbone_keys"]
    assert torch.equal(target.agent_encoder[0].weight, source.agent_encoder[0].weight)
    assert target.agent_encoder[0].weight.requires_grad is False
    assert target.policy_head[0].weight.requires_grad is True


def test_quick_runner_smoke(tmp_path: Path) -> None:
    device = auto_device("cpu")
    rows = run_single_seed(
        seed=DEFAULT_SEEDS[0],
        methods=("transfer_frozen", "scratch"),
        device=device,
        source_config=quick_source_config(),
        sequential_config=quick_sequential_config(),
    )
    assert len(rows) == 2
    assert {row["method"] for row in rows} == {"transfer_frozen", "scratch"}
    for row in rows:
        assert "heldout" in row["rollout_eval"]
        assert torch.isfinite(torch.tensor(row["rollout_eval"]["heldout"]["normalized_return"]))
    output = tmp_path / "sequential.json"
    payload = {
        "methods": list(METHODS),
        "results": rows,
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    parsed = json.loads(output.read_text(encoding="utf-8"))
    assert len(parsed["results"]) == 2


def test_capability_ablated_dataset_keeps_same_outer_shape() -> None:
    device = auto_device("cpu")
    dataset = generate_sequential_dataset(
        episodes=8,
        split=TRAIN_SPLIT.name,
        seed=99,
        device=device,
        capability_ablated=True,
    )
    assert dataset["agent_base"].shape[0] == 8
    assert dataset["task_base"].shape[1] == TRAIN_SPLIT.horizon
