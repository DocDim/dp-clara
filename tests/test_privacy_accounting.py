import math

import numpy as np
import pytest

from src.dp_clara.privacy import (
    aggregate_vector_l1_sensitivity,
    poisson_amplified_epsilon,
    total_epsilon,
)


def test_poisson_amplification_and_full_sampling_endpoints():
    q = 0.1
    epsilon = 1.0
    assert poisson_amplified_epsilon(q, epsilon) == pytest.approx(
        math.log1p(q * math.expm1(epsilon))
    )
    assert poisson_amplified_epsilon(1.0, epsilon) == pytest.approx(epsilon)


def test_composition_does_not_charge_unused_selection_for_one_run():
    one_run = total_epsilon(0.1, 1.0, 0.7, 0.2, runs=1)
    multiple_runs = total_epsilon(0.1, 1.0, 0.7, 0.2, runs=3)
    amplified = poisson_amplified_epsilon(0.1, 1.0)
    assert one_run == pytest.approx(amplified + 0.2)
    assert multiple_runs == pytest.approx(3 * amplified + 0.7 + 0.2)


def test_composition_amplifies_once_per_reused_bernoulli_sample():
    q, epsilon_run = 0.5, 0.8
    expected = poisson_amplified_epsilon(q, epsilon_run)
    assert total_epsilon(q, epsilon_run, 0.4, 0.3, runs=1) == pytest.approx(
        expected + 0.3
    )


def test_joint_cluster_aggregate_sensitivity():
    # One row contributes one cluster count, one normalized value per numeric
    # column, and at most one one-hot bin per categorical column.
    assert aggregate_vector_l1_sensitivity(3, 2) == 6
    with pytest.raises(ValueError):
        aggregate_vector_l1_sensitivity(0, 0)


def test_add_remove_neighbor_contributions_respect_declared_sensitivities():
    numeric_bounds = (0.0, 100.0)
    categories = (("F", "M"), ("Private", "Public"))
    dimensions = 1 + len(categories)
    centers = ((0.0, "F", "Private"), (100.0, "M", "Public"))
    added_row = (150.0, "M", "Private")

    def contribution(row, center_id):
        block_size = 1 + 1 + sum(len(domain) for domain in categories)
        vector = np.zeros(2 * block_size)
        offset = center_id * block_size
        vector[offset] = 1.0
        bounded = min(numeric_bounds[1], max(numeric_bounds[0], row[0]))
        vector[offset + 1] = (
            bounded - numeric_bounds[0]
        ) / (numeric_bounds[1] - numeric_bounds[0])
        position = offset + 2
        for value, domain in zip(row[1:], categories):
            if value in domain:
                vector[position + domain.index(value)] = 1.0
            position += len(domain)
        return vector

    neighboring_delta = contribution(added_row, center_id=1)
    assert np.linalg.norm(neighboring_delta, ord=1) <= 1 + dimensions

    candidate_costs = []
    for center in centers:
        numeric_distance = abs(
            min(numeric_bounds[1], max(numeric_bounds[0], added_row[0]))
            - center[0]
        ) / (numeric_bounds[1] - numeric_bounds[0])
        categorical_distance = sum(
            value != center_value
            for value, center_value in zip(added_row[1:], center[1:])
        )
        candidate_costs.append(
            (numeric_distance + categorical_distance) / dimensions
        )
    assert np.linalg.norm(candidate_costs, ord=np.inf) <= 1.0

    weight_delta = np.array([0.0, 1.0])
    assert np.linalg.norm(weight_delta, ord=1) == 1.0


@pytest.mark.parametrize("q", [1e-6, 0.01, 0.05, 0.1, 1 / 3, 0.5, 0.7777, 1.0])
def test_effective_sampling_rate_bounds_postgres_bernoulli_rate(q):
    from src.dp_clara.privacy import effective_sampling_rate, tablesample_percent

    percent = tablesample_percent(q)
    assert percent <= q * 100.0
    # Mirror tsm_bernoulli: cutoff = rint(2**32 * float4_percent / 100).
    actual_rate = round(2.0**32 * percent / 100.0) / 2.0**32
    assert actual_rate <= effective_sampling_rate(q) <= 1.0
    assert abs(effective_sampling_rate(q) - q) < 1e-6
