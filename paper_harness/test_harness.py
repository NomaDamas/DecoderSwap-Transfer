from paper_harness.harness import unknown_score, weighted_sample


def test_unknown_score_rewards_impact_and_penalizes_cost():
    high = {"impact": 5, "uncertainty": 5, "falsifiability": 5, "cost": 1}
    costly = {"impact": 5, "uncertainty": 5, "falsifiability": 5, "cost": 5}
    assert unknown_score(high) > unknown_score(costly)


def test_weighted_sample_is_seeded_and_without_replacement():
    rows = [
        {
            "id": str(index),
            "impact": index + 1,
            "uncertainty": 2,
            "falsifiability": 3,
            "cost": 1,
        }
        for index in range(6)
    ]
    first = weighted_sample(rows, count=4, seed=7)
    second = weighted_sample(rows, count=4, seed=7)
    assert first == second
    assert len({row["id"] for row in first}) == 4
