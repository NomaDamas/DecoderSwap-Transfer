import json

import numpy as np
import torch

from research.team_transfer.benchmark import (
    assignment_metrics,
    decode_assignment,
    generate_examples,
    intervene_capabilities,
    oracle_assignment,
    pad_batch,
)
from research.team_transfer.models import (
    CapabilityHypernetworkPolicy,
    PrimitiveSetPolicy,
    TransportSetPolicy,
)
from research.team_transfer.run_experiments import evaluate_intervention
from research.team_transfer.run_vessl_parallel import (
    METHODS as SHARD_METHODS,
    SEEDS as SHARD_SEEDS,
    load_shard,
    merge_results,
)


def test_oracle_assigns_each_task_once():
    example = generate_examples(1, 7, "iid")[0]
    labels, _ = oracle_assignment(example.agents, example.tasks)
    assigned = labels[labels < len(example.tasks)]
    assert len(assigned) == len(np.unique(assigned))
    assert len(assigned) == len(example.tasks)


def test_train_and_heldout_compositions_do_not_overlap():
    train = generate_examples(100, 11, "train", include_type_one_hot=False)
    heldout = generate_examples(
        100,
        12,
        "task_composition",
        include_type_one_hot=False,
    )
    train_types = {
        tuple(np.argmax(example.tasks[:, :4], axis=1).tolist())
        for example in train
    }
    heldout_types = {
        tuple(np.argmax(example.tasks[:, :4], axis=1).tolist())
        for example in heldout
    }
    assert train_types.isdisjoint(heldout_types)


def test_primitive_policy_is_permutation_equivariant():
    torch.manual_seed(3)
    example = generate_examples(1, 31, "iid")[0]
    batch = pad_batch([example])
    model = PrimitiveSetPolicy(hidden=32)
    model.eval()
    agents = torch.tensor(batch["agents"])
    tasks = torch.tensor(batch["tasks"])
    agent_mask = torch.tensor(batch["agent_mask"])
    task_mask = torch.tensor(batch["task_mask"])
    with torch.no_grad():
        original = model(agents, tasks, agent_mask, task_mask)
        n_agents = len(example.agents)
        permutation = torch.randperm(n_agents)
        inverse = torch.argsort(permutation)
        permuted_agents = agents.clone()
        permuted_agents[:, :n_agents] = agents[:, permutation]
        permuted = model(permuted_agents, tasks, agent_mask, task_mask)
    assert torch.allclose(original[:, :n_agents], permuted[:, :n_agents][:, inverse], atol=1e-5)


def test_capability_hypernetwork_is_permutation_equivariant():
    torch.manual_seed(5)
    example = generate_examples(1, 33, "iid")[0]
    batch = pad_batch([example])
    model = CapabilityHypernetworkPolicy(hidden=32)
    model.eval()
    agents = torch.tensor(batch["agents"])
    tasks = torch.tensor(batch["tasks"])
    agent_mask = torch.tensor(batch["agent_mask"])
    task_mask = torch.tensor(batch["task_mask"])
    with torch.no_grad():
        original = model(agents, tasks, agent_mask, task_mask)
        n_agents = len(example.agents)
        permutation = torch.randperm(n_agents)
        inverse = torch.argsort(permutation)
        permuted_agents = agents.clone()
        permuted_agents[:, :n_agents] = agents[:, permutation]
        permuted = model(permuted_agents, tasks, agent_mask, task_mask)
    assert torch.allclose(
        original[:, :n_agents],
        permuted[:, :n_agents][:, inverse],
        atol=1e-5,
    )


def test_hungarian_decoder_eliminates_task_collisions():
    scores = np.asarray(
        [
            [5.0, 1.0, 0.0],
            [4.0, 3.0, 0.0],
            [2.0, 2.0, 1.0],
        ],
        dtype=np.float32,
    )
    prediction = decode_assignment(scores, decoder="hungarian")
    selected = prediction[prediction < 2]
    assert len(selected) == len(np.unique(selected))


def test_sinkhorn_decoder_reduces_collision_pressure():
    scores = np.asarray(
        [
            [5.0, 1.0, 0.0],
            [4.0, 3.0, 0.0],
            [2.0, 2.0, 1.0],
        ],
        dtype=np.float32,
    )
    independent = decode_assignment(scores, decoder="independent")
    sinkhorn = decode_assignment(scores, decoder="sinkhorn")
    independent_collisions = len(independent[independent < 2]) - len(
        np.unique(independent[independent < 2])
    )
    sinkhorn_collisions = len(sinkhorn[sinkhorn < 2]) - len(
        np.unique(sinkhorn[sinkhorn < 2])
    )
    assert sinkhorn_collisions < independent_collisions


def test_capability_shuffle_is_non_degenerate():
    examples = generate_examples(8, 123, "iid")
    shuffled = intervene_capabilities(examples, seed=456, mode="shuffle")
    assert any(
        not np.array_equal(before.agents, after.agents)
        for before, after in zip(examples, shuffled)
    )
    assert all(
        np.array_equal(before.labels, after.labels)
        for before, after in zip(examples, shuffled)
    )


def test_counterfactual_capability_noise_recomputes_truth():
    examples = generate_examples(32, 223, "iid")
    counterfactual = intervene_capabilities(
        examples,
        seed=224,
        mode="noise",
        relabel=True,
    )
    assert any(
        not np.array_equal(before.labels, after.labels)
        for before, after in zip(examples, counterfactual)
    )
    assert any(
        before.oracle_utility != after.oracle_utility
        for before, after in zip(examples, counterfactual)
    )


def test_transport_policy_contract():
    examples = generate_examples(4, 321, "iid")
    batch = pad_batch(examples)
    model = TransportSetPolicy(hidden=16)
    logits = model(
        torch.as_tensor(batch["agents"]),
        torch.as_tensor(batch["tasks"]),
        torch.as_tensor(batch["agent_mask"]),
        torch.as_tensor(batch["task_mask"]),
    )
    assert logits.shape == (4, 8, 6)
    metrics = assignment_metrics(logits.detach().numpy(), examples)
    assert 0.0 <= metrics["collision_rate"] <= 1.0


def test_transport_policy_backpropagates_through_normalization():
    examples = generate_examples(4, 654, "iid", include_type_one_hot=False)
    batch = pad_batch(examples)
    model = TransportSetPolicy(hidden=16)
    logits = model(
        torch.as_tensor(batch["agents"]),
        torch.as_tensor(batch["tasks"]),
        torch.as_tensor(batch["agent_mask"]),
        torch.as_tensor(batch["task_mask"]),
    )
    labels = torch.as_tensor(batch["labels"])
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1),
        labels.flatten(),
        ignore_index=-100,
    )
    loss.backward()
    gradient = model.agent_encoder[0].weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


def test_vectorized_transport_matches_reference():
    torch.manual_seed(91)
    examples = generate_examples(6, 876, "iid", include_type_one_hot=False)
    batch = pad_batch(examples)
    agent_mask = torch.as_tensor(batch["agent_mask"])
    task_mask = torch.as_tensor(batch["task_mask"])
    pair_logits = torch.randn(6, 8, 5)
    idle_logits = torch.randn(6, 8)
    model = TransportSetPolicy(hidden=16, sinkhorn_steps=8)
    actual = model._transport_logits(
        pair_logits,
        idle_logits,
        agent_mask,
        task_mask,
    )

    expected = torch.full_like(actual, torch.finfo(actual.dtype).min)
    for batch_index, example in enumerate(examples):
        n_agents = len(example.agents)
        n_tasks = len(example.tasks)
        transport = pair_logits.new_zeros((n_agents, n_agents))
        transport[:, :n_tasks] = pair_logits[
            batch_index,
            :n_agents,
            :n_tasks,
        ]
        transport[:, n_tasks:] = idle_logits[
            batch_index,
            :n_agents,
            None,
        ]
        for _ in range(8):
            transport = transport - torch.logsumexp(
                transport,
                dim=1,
                keepdim=True,
            )
            transport = transport - torch.logsumexp(
                transport,
                dim=0,
                keepdim=True,
            )
        expected[batch_index, :n_agents, :n_tasks] = transport[:, :n_tasks]
        if n_agents > n_tasks:
            expected[batch_index, :n_agents, 5] = torch.logsumexp(
                transport[:, n_tasks:],
                dim=1,
            )
    valid = torch.isfinite(expected) & (expected > -1e20)
    assert torch.allclose(actual[valid], expected[valid], atol=1e-5)


def test_intervention_is_scored_against_true_capabilities():
    examples = generate_examples(4, 999, "iid")
    intervened = intervene_capabilities(examples, seed=1000, mode="shuffle")
    model = PrimitiveSetPolicy(hidden=16)
    metrics = evaluate_intervention(
        model,
        intervened,
        examples,
        torch.device("cpu"),
    )
    assert 0.0 <= metrics["utility_ratio"] <= 1.0


def test_vessl_resume_rejects_mismatched_shard(tmp_path):
    shard = tmp_path / "seed_11_transport_set.json"
    shard.write_text(
        json.dumps(
            {
                "benchmark_variant": {"include_task_type_one_hot": False},
                "methods": ["set_transformer"],
                "seeds": [11],
                "results": [{"seed": 11, "method": "set_transformer"}],
            }
        )
    )
    try:
        load_shard(
            shard,
            expected_seed=11,
            expected_method="transport_set",
        )
    except ValueError as error:
        assert "method mismatch" in str(error)
    else:
        raise AssertionError("mismatched shard was accepted")


def test_vessl_merge_records_actual_provenance(tmp_path):
    shards = []
    for seed in SHARD_SEEDS:
        for method in SHARD_METHODS:
            shard = tmp_path / f"seed_{seed}_{method}.json"
            shard.write_text(
                json.dumps(
                    {
                        "device": "cpu",
                        "benchmark_variant": {
                            "include_task_type_one_hot": False
                        },
                        "candidate_configs": {method: []},
                        "methods": [method],
                        "seeds": [seed],
                        "splits": ["iid"],
                        "results": [{"seed": seed, "method": method}],
                    }
                )
            )
            shards.append(shard)
    output = tmp_path / "merged.json"
    merge_results(shards, output, execution_label="local-cpu-fallback")
    merged = json.loads(output.read_text())
    assert merged["device"] == "cpu"
    assert merged["execution_provenance"] == {
        "label": "local-cpu-fallback",
        "shard_count": 25,
        "source_devices": ["cpu"],
    }
