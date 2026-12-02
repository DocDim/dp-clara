import math
import struct


def tablesample_percent(q: float) -> float:
    """Largest float4 percentage not above 100*q.

    PostgreSQL's BERNOULLI sampler takes its percentage as float4.
    """
    if not math.isfinite(q) or not 0.0 < q <= 1.0:
        raise ValueError("q must be finite and in (0, 1]")
    target = q * 100.0
    value = struct.unpack("f", struct.pack("f", target))[0]
    if value > target:
        bits = struct.unpack("I", struct.pack("f", value))[0]
        value = struct.unpack("f", struct.pack("I", bits - 1))[0]
    return value


def effective_sampling_rate(q: float) -> float:
    """Upper bound on PostgreSQL's actual BERNOULLI inclusion probability.

    The float4 percentage is rounded to a 32-bit hash cutoff, which can add
    up to half of 2**-32 to the rate; 2**-32 of slack covers it.
    """
    return min(1.0, tablesample_percent(q) / 100.0 + 2.0**-32)


def poisson_amplified_epsilon(q: float, epsilon: float) -> float:
    if not math.isfinite(q) or not 0.0 < q <= 1.0:
        raise ValueError("q must be finite and in (0, 1]")
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and non-negative")
    return math.log1p(q * math.expm1(epsilon))


def total_epsilon(
    q: float,
    epsilon_run: float,
    epsilon_select: float,
    epsilon_weights: float,
    runs: int,
) -> float:
    if runs < 1:
        raise ValueError("runs must be positive")
    if not math.isfinite(epsilon_run) or epsilon_run <= 0:
        raise ValueError("epsilon_run must be finite and positive")
    if not math.isfinite(epsilon_select) or epsilon_select < 0:
        raise ValueError("epsilon_select must be finite and non-negative")
    if not math.isfinite(epsilon_weights) or epsilon_weights <= 0:
        raise ValueError("epsilon_weights must be finite and positive")
    selection_cost = epsilon_select if runs > 1 else 0.0
    return (
        runs * poisson_amplified_epsilon(effective_sampling_rate(q), epsilon_run)
        + selection_cost
        + epsilon_weights
    )


def aggregate_vector_l1_sensitivity(
    numeric_dimensions: int,
    categorical_dimensions: int,
) -> int:
    if numeric_dimensions < 0 or categorical_dimensions < 0:
        raise ValueError("dimension counts must be non-negative")
    if numeric_dimensions + categorical_dimensions == 0:
        raise ValueError("at least one data dimension is required")
    return 1 + numeric_dimensions + categorical_dimensions
