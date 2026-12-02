import json

import numpy as np
import pandas as pd

from benchmarks.experiment_evaluation import (
    evaluate_kernelshap_fidelity,
    fit_no_noise_clara,
    mean_gower_distortion,
    random_rows_background,
)
from benchmarks import run_parameter_sweep
from benchmarks.run_parameter_sweep import _summary, run_sweep


def test_nonprivate_background_baselines_cover_numeric_and_categorical_features():
    frame = pd.DataFrame(
        {
            "age": [10, 11, 12, 80, 81, 82],
            "sex": ["F", "F", "F", "M", "M", "M"],
        }
    )
    bounds = {"age": (0.0, 100.0)}
    domains = {"sex": ("F", "M")}
    centers, weights = fit_no_noise_clara(
        frame,
        bounds,
        domains,
        k=2,
        r=2,
        t=3,
        q=1.0,
        seed=17,
        integer_numeric=("age",),
    )
    repeated_centers, repeated_weights = fit_no_noise_clara(
        frame,
        bounds,
        domains,
        k=2,
        r=2,
        t=3,
        q=1.0,
        seed=17,
        integer_numeric=("age",),
    )
    random_centers, random_weights = random_rows_background(
        frame, ("age", "sex"), k=2, seed=3
    )

    assert centers.shape == (2, 2)
    assert np.array_equal(centers, repeated_centers)
    assert np.array_equal(weights, repeated_weights)
    assert np.all((centers[:, 0].astype(float) >= 0.0) & (centers[:, 0].astype(float) <= 100.0))
    assert np.all(centers[:, 0].astype(float) == np.floor(centers[:, 0].astype(float)))
    assert set(centers[:, 1]).issubset({"F", "M"})
    assert np.isclose(weights.sum(), 1.0)
    assert random_centers.shape == (2, 2)
    assert np.allclose(random_weights, [0.5, 0.5])
    assert mean_gower_distortion(frame, centers, bounds, domains) < 0.1


def test_kernelshap_fidelity_compares_weighted_backgrounds_on_all_features():
    def predict(rows):
        values = np.asarray(rows, dtype=object)
        return (
            values[:, 0].astype(float) / 100.0
            + (values[:, 1] == "M").astype(float) * 0.2
        )

    reference = np.array(
        [[10, "F"], [20, "M"], [40, "F"], [60, "M"], [80, "F"]],
        dtype=object,
    )
    result = evaluate_kernelshap_fidelity(
        predict,
        reference,
        {
            "weighted": (
                np.array([[15, "F"], [75, "M"]], dtype=object),
                np.array([0.75, 0.25]),
            )
        },
        np.array([[30, "M"], [70, "F"]], dtype=object),
        ("age", "sex"),
        nsamples=8,
    )

    assert result["feature_count"] == 2
    assert result["features"] == ["age", "sex"]
    score = result["results"]["weighted"]
    assert np.isfinite(score["attribution_rmse"])
    assert np.isfinite(score["attribution_mae"])
    assert np.isfinite(score["additivity_rmse"])


def test_sweep_summary_supports_incremental_results():
    summary = _summary(
        [
            {
                "epsilon_run": 0.5,
                "q": 0.05,
                "epsilon_total": 1.1,
                "runtime_seconds": 2.0,
                "all_feature_gower_distortion": {
                    "Random rows": 0.2,
                    "No-noise CLARA": 0.1,
                    "DP-CLARA": 0.3,
                },
            }
        ]
    )

    assert len(summary) == 1
    assert summary[0]["replicates"] == 1
    assert summary[0]["all_feature_gower_distortion"]["DP-CLARA"] == {
        "mean": 0.3,
        "sample_std": 0.0,
    }


def test_parameter_sweep_requires_ten_or_more_seeds():
    import pytest

    with pytest.raises(ValueError, match="at least 10"):
        run_sweep(seed_count=9)


def test_sweep_resume_prefers_latest_compatible_checkpoint(tmp_path, monkeypatch):
    result_path = tmp_path / "sweep.json"
    monkeypatch.setattr(run_parameter_sweep, "RESULT_PATH", result_path)
    checkpoint = {
        "status": "running",
        "seed_count": 10,
        "replicate_seeds": list(
            range(
                run_parameter_sweep.SEED_START,
                run_parameter_sweep.SEED_START + 10,
            )
        ),
        "rows": 100,
        "features": ["age", "sex"],
        "grid": {
            "epsilon_run": list(run_parameter_sweep.EPSILON_RUN_GRID),
            "q": list(run_parameter_sweep.SAMPLE_RATE_GRID),
            "epsilon_select": run_parameter_sweep.EPSILON_SELECT,
            "epsilon_weights": run_parameter_sweep.EPSILON_WEIGHTS,
            "k": run_parameter_sweep.K,
            "r": run_parameter_sweep.R,
            "t": run_parameter_sweep.T,
        },
        "results": [],
    }
    result_path.write_text('{"status":"stale"}', encoding="utf-8")
    temporary_path = result_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps({**checkpoint, "marker": "latest"}),
        encoding="utf-8",
    )

    loaded = run_parameter_sweep._load_resume_payload(
        10,
        checkpoint["replicate_seeds"],
        100,
        ["age", "sex"],
    )

    assert loaded["marker"] == "latest"
