from collections.abc import Callable, Mapping, Sequence
import math

import numpy as np
import pandas as pd


def _feature_arrays(
    frame: pd.DataFrame,
    numeric_bounds: Mapping[str, tuple[float, float]],
    categorical_domains: Mapping[str, Sequence[str]],
) -> tuple[np.ndarray, np.ndarray]:
    numeric = np.empty((len(frame), len(numeric_bounds)), dtype=float)
    for index, (column, (lower, upper)) in enumerate(numeric_bounds.items()):
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        values = np.where(np.isnan(values), (lower + upper) / 2.0, values)
        numeric[:, index] = np.clip(values, lower, upper)
    categorical = frame[list(categorical_domains)].to_numpy(dtype=object)
    return numeric, categorical


def _gower_distances(
    numeric_data: np.ndarray,
    categorical_data: np.ndarray,
    numeric_centers: np.ndarray,
    categorical_centers: np.ndarray,
    numeric_bounds: Mapping[str, tuple[float, float]],
) -> np.ndarray:
    dimension_count = numeric_centers.shape[1] + categorical_centers.shape[1]
    if dimension_count == 0:
        raise ValueError("at least one feature is required")

    distances = np.zeros((len(numeric_data), len(numeric_centers)), dtype=float)
    if numeric_centers.shape[1]:
        ranges = np.array(
            [upper - lower for lower, upper in numeric_bounds.values()],
            dtype=float,
        )
        distances += (
            np.abs(numeric_data[:, None, :] - numeric_centers[None, :, :])
            / ranges
        ).sum(axis=2)

    if categorical_centers.shape[1]:
        for column_index in range(categorical_centers.shape[1]):
            observed = categorical_data[:, column_index]
            missing = pd.isna(observed)
            for center_index, center_value in enumerate(
                categorical_centers[:, column_index]
            ):
                mismatch = np.fromiter(
                    (
                        bool(is_missing) or value != center_value
                        for value, is_missing in zip(observed, missing)
                    ),
                    dtype=bool,
                    count=len(observed),
                )
                distances[:, center_index] += mismatch.astype(float)

    return distances / dimension_count


def _split_centers(
    centers: np.ndarray,
    numeric_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(centers, dtype=object)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("centers must be a non-empty 2D array")
    numeric = values[:, :numeric_count].astype(float)
    categorical = values[:, numeric_count:]
    return numeric, categorical


def random_rows_background(
    frame: pd.DataFrame,
    feature_names: Sequence[str],
    k: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if frame.empty or k < 1:
        raise ValueError("a non-empty frame and positive k are required")
    rng = np.random.default_rng(seed)
    row_indices = rng.choice(len(frame), size=k, replace=k > len(frame))
    centers = frame.iloc[row_indices][list(feature_names)].to_numpy(dtype=object)
    return centers, np.full(k, 1.0 / k, dtype=float)


def fit_no_noise_clara(
    frame: pd.DataFrame,
    numeric_bounds: Mapping[str, tuple[float, float]],
    categorical_domains: Mapping[str, Sequence[str]],
    *,
    k: int,
    r: int,
    t: int,
    q: float,
    seed: int,
    integer_numeric: Sequence[str] = (),
) -> tuple[np.ndarray, np.ndarray]:
    if frame.empty or k < 1 or r < 1 or t < 1 or not 0.0 < q <= 1.0:
        raise ValueError("invalid no-noise CLARA input")
    numeric_data, categorical_data = _feature_arrays(
        frame, numeric_bounds, categorical_domains
    )
    if numeric_data.shape[1] + categorical_data.shape[1] == 0:
        raise ValueError("at least one feature is required")

    rng = np.random.default_rng(seed)
    lower = np.array([bounds[0] for bounds in numeric_bounds.values()], dtype=float)
    upper = np.array([bounds[1] for bounds in numeric_bounds.values()], dtype=float)
    best_cost = float("inf")
    best_numeric_centers = None
    best_categorical_centers = None

    for _ in range(r):
        sample_mask = rng.random(len(frame)) < q
        sample_numeric = numeric_data[sample_mask]
        sample_categorical = categorical_data[sample_mask]
        numeric_centers = (
            rng.uniform(lower, upper, size=(k, len(lower)))
            if len(lower)
            else np.empty((k, 0), dtype=float)
        )
        categorical_centers = np.empty(
            (k, len(categorical_domains)), dtype=object
        )
        for column_index, domain in enumerate(categorical_domains.values()):
            categorical_centers[:, column_index] = rng.choice(domain, size=k)

        for _ in range(t):
            distances = _gower_distances(
                sample_numeric,
                sample_categorical,
                numeric_centers,
                categorical_centers,
                numeric_bounds,
            )
            assignments = np.argmin(distances, axis=1)
            for center_index in range(k):
                members = np.flatnonzero(assignments == center_index)
                if not len(members):
                    if len(lower):
                        numeric_centers[center_index] = rng.uniform(lower, upper)
                    for column_index, domain in enumerate(
                        categorical_domains.values()
                    ):
                        categorical_centers[center_index, column_index] = domain[0]
                    continue
                if len(lower):
                    numeric_centers[center_index] = sample_numeric[members].mean(
                        axis=0
                    )
                    for column_index, column in enumerate(numeric_bounds):
                        if column in integer_numeric:
                            value = numeric_centers[center_index, column_index]
                            numeric_centers[center_index, column_index] = (
                                math.floor(value + 0.5)
                                if value >= 0.0
                                else math.ceil(value - 0.5)
                            )
                for column_index, domain in enumerate(
                    categorical_domains.values()
                ):
                    observed = sample_categorical[members, column_index]
                    counts = [
                        sum(
                            not pd.isna(value) and value == category
                            for value in observed
                        )
                        for category in domain
                    ]
                    categorical_centers[center_index, column_index] = domain[
                        int(np.argmax(counts))
                    ]

        full_distances = _gower_distances(
            numeric_data,
            categorical_data,
            numeric_centers,
            categorical_centers,
            numeric_bounds,
        )
        cost = float(np.min(full_distances, axis=1).sum())
        if cost < best_cost:
            best_cost = cost
            best_numeric_centers = numeric_centers.copy()
            best_categorical_centers = categorical_centers.copy()

    if best_numeric_centers is None or best_categorical_centers is None:
        raise RuntimeError("no no-noise candidate was produced")
    assignments = np.argmin(
        _gower_distances(
            numeric_data,
            categorical_data,
            best_numeric_centers,
            best_categorical_centers,
            numeric_bounds,
        ),
        axis=1,
    )
    counts = np.bincount(assignments, minlength=k).astype(float)
    centers = np.empty(
        (k, len(numeric_bounds) + len(categorical_domains)), dtype=object
    )
    centers[:, : len(numeric_bounds)] = best_numeric_centers
    centers[:, len(numeric_bounds) :] = best_categorical_centers
    return centers, counts / counts.sum()


def mean_gower_distortion(
    frame: pd.DataFrame,
    centers: np.ndarray,
    numeric_bounds: Mapping[str, tuple[float, float]],
    categorical_domains: Mapping[str, Sequence[str]],
) -> float:
    numeric_data, categorical_data = _feature_arrays(
        frame, numeric_bounds, categorical_domains
    )
    numeric_centers, categorical_centers = _split_centers(
        centers, len(numeric_bounds)
    )
    distances = _gower_distances(
        numeric_data,
        categorical_data,
        numeric_centers,
        categorical_centers,
        numeric_bounds,
    )
    return float(np.min(distances, axis=1).mean())


def evaluate_kernelshap_fidelity(
    predict: Callable[[np.ndarray], np.ndarray],
    reference_background: np.ndarray,
    backgrounds: Mapping[str, tuple[np.ndarray, np.ndarray]],
    explanation_rows: np.ndarray,
    feature_names: Sequence[str],
    *,
    nsamples: int = 64,
) -> dict[str, object]:
    import shap
    from shap.utils._legacy import DenseData

    names = list(feature_names)
    rows = np.asarray(explanation_rows, dtype=object)
    reference = np.asarray(reference_background, dtype=object)
    if rows.ndim != 2 or rows.shape[1] != len(names):
        raise ValueError("explanation rows must match feature_names")
    if reference.ndim != 2 or reference.shape[1] != len(names) or not len(reference):
        raise ValueError("reference background must match feature_names")
    if nsamples < 1:
        raise ValueError("nsamples must be positive")

    groups = [np.array([index]) for index in range(len(names))]

    def explain(background: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float]:
        values = np.asarray(background, dtype=object)
        normalized_weights = np.asarray(weights, dtype=float).copy()
        if (
            values.ndim != 2
            or values.shape[1] != len(names)
            or normalized_weights.shape != (len(values),)
            or not np.isfinite(normalized_weights).all()
            or np.any(normalized_weights < 0.0)
            or normalized_weights.sum() <= 0.0
        ):
            raise ValueError("each background needs valid centers and weights")
        data = DenseData(values, names, groups, normalized_weights)
        explainer = shap.KernelExplainer(predict, data, feature_names=names)
        shap_values = explainer.shap_values(
            rows, nsamples=nsamples, l1_reg=0, silent=True
        )
        contributions = np.asarray(shap_values, dtype=float)
        if contributions.ndim == 3 and contributions.shape[-1] == 1:
            contributions = contributions[..., 0]
        if contributions.shape != (len(rows), len(names)):
            raise ValueError("KernelSHAP returned an unexpected attribution shape")
        expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        return contributions, expected_value

    reference_values, _ = explain(
        reference, np.full(len(reference), 1.0 / len(reference))
    )
    reference_mean = float(reference_values.mean())
    reference_variance = float(np.square(reference_values - reference_mean).sum())
    scores: dict[str, dict[str, float | None]] = {}
    prediction = np.asarray(predict(rows), dtype=float).reshape(-1)

    for name, (centers, weights) in backgrounds.items():
        contributions, expected_value = explain(centers, weights)
        difference = contributions - reference_values
        squared_error = float(np.square(difference).mean())
        additive_error = prediction - (
            expected_value + contributions.sum(axis=1)
        )
        scores[name] = {
            "attribution_rmse": float(np.sqrt(squared_error)),
            "attribution_mae": float(np.abs(difference).mean()),
            "attribution_r2": (
                float(1.0 - np.square(difference).sum() / reference_variance)
                if reference_variance > 0.0
                else None
            ),
            "additivity_rmse": float(np.sqrt(np.square(additive_error).mean())),
        }

    return {
        "features": names,
        "feature_count": len(names),
        "explained_rows": len(rows),
        "reference_background_rows": len(reference),
        "nsamples": nsamples,
        "metric": "KernelSHAP attribution agreement with a uniform reference background",
        "attribution_units": "model output units",
        "results": scores,
    }
