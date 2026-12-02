import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from benchmarks.experiment_evaluation import (
    fit_no_noise_clara,
    mean_gower_distortion,
    random_rows_background,
)
from benchmarks.run_real_experiment import (
    ADMIN_DSN,
    PUBLIC_CATEGORICAL_DOMAINS,
    PUBLIC_NUMERIC_BOUNDS,
    load_adult,
    prepare_experiment_database,
)
from dp_clara.client import DPClaraClient
from dp_clara.privacy import total_epsilon
from dp_clara.schema import CategoricalDomain, NumericBound, PublicSchema


SEED_START = 20261201
EPSILON_RUN_GRID = (0.5, 1.0)
SAMPLE_RATE_GRID = (0.05, 0.1)
EPSILON_SELECT = 0.5
EPSILON_WEIGHTS = 0.5
K = 8
R = 3
T = 5
RESULT_PATH = ROOT / "benchmarks" / "results" / "real_experiment_sweep.json"
MARKDOWN_PATH = ROOT / "benchmarks" / "results" / "real_experiment_sweep.md"


def _summary(results):
    summaries = []
    for epsilon_run in EPSILON_RUN_GRID:
        for q in SAMPLE_RATE_GRID:
            group = [
                result
                for result in results
                if result["epsilon_run"] == epsilon_run and result["q"] == q
            ]
            if not group:
                continue
            distortion = {}
            for name in ("Random rows", "No-noise CLARA", "DP-CLARA"):
                values = np.array(
                    [
                        result["all_feature_gower_distortion"][name]
                        for result in group
                    ],
                    dtype=float,
                )
                distortion[name] = {
                    "mean": float(values.mean()),
                    "sample_std": (
                        float(values.std(ddof=1)) if len(values) > 1 else 0.0
                    ),
                }
            runtimes = np.array(
                [result["runtime_seconds"] for result in group], dtype=float
            )
            summaries.append(
                {
                    "epsilon_run": epsilon_run,
                    "q": q,
                    "replicates": len(group),
                    "epsilon_total_per_fit": group[0]["epsilon_total"],
                    "runtime_seconds": {
                        "mean": float(runtimes.mean()),
                        "sample_std": (
                            float(runtimes.std(ddof=1)) if len(runtimes) > 1 else 0.0
                        ),
                    },
                    "all_feature_gower_distortion": distortion,
                }
            )
    return summaries


def _persist(payload):
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = RESULT_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for attempt in range(4):
        try:
            temporary_path.replace(RESULT_PATH)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.25 * (2 ** attempt))


def _write_markdown(payload):
    rows = [
        "# DP-CLARA epsilon and sample-rate sweep",
        "",
        f"- Dataset: UCI Adult Census ({payload['rows']:,} rows).",
        f"- Replicates per setting: {payload['seed_count']}.",
        f"- Grid: `epsilon_run={EPSILON_RUN_GRID}`, `q={SAMPLE_RATE_GRID}`.",
        f"- Fixed parameters: `k={K}`, `r={R}`, `t={T}`, "
        f"`epsilon_select={EPSILON_SELECT}`, `epsilon_weights={EPSILON_WEIGHTS}`.",
        "- Each replicate seed controls host-side random-row and no-noise "
        "baselines. The database uses independent OS-backed randomness and "
        "does not accept or reuse those seeds.",
        "- Scores are all-feature mean nearest-center Gower distortion; "
        "host-side baseline scores are non-private diagnostics.",
        "",
        "| `epsilon_run` | `q` | Epsilon per fit | Replicates | "
        "Random rows mean (SD) | No-noise mean (SD) | DP-CLARA mean (SD) | "
        "DP runtime mean (SD), s |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in payload["summary"]:
        distortion = summary["all_feature_gower_distortion"]
        runtime = summary["runtime_seconds"]
        rows.append(
            f"| {summary['epsilon_run']:.2f} | {summary['q']:.2f} "
            f"| {summary['epsilon_total_per_fit']:.5f} "
            f"| {summary['replicates']} "
            f"| {distortion['Random rows']['mean']:.5f} "
            f"({distortion['Random rows']['sample_std']:.5f}) "
            f"| {distortion['No-noise CLARA']['mean']:.5f} "
            f"({distortion['No-noise CLARA']['sample_std']:.5f}) "
            f"| {distortion['DP-CLARA']['mean']:.5f} "
            f"({distortion['DP-CLARA']['sample_std']:.5f}) "
            f"| {runtime['mean']:.2f} ({runtime['sample_std']:.2f}) |"
        )
    rows.extend(
        [
            "",
            "The epsilon column is the composed charge for one fit. Each row "
            "of the JSON contains its own audit ID and replicate seed. "
            "The seed labels do not seed DP noise.",
            "",
            "This is a small empirical utility sweep, not a privacy proof or "
            "a formal certification. The 10-or-more-seed variability includes "
            "independent DP randomness and deterministic host-side baselines.",
        ]
    )
    MARKDOWN_PATH.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _load_resume_payload(seed_count, seeds, rows, features):
    candidates = [
        path
        for path in (
            RESULT_PATH,
            RESULT_PATH.with_suffix(".json.tmp"),
        )
        if path.exists()
    ]
    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        expected_grid = {
            "epsilon_run": list(EPSILON_RUN_GRID),
            "q": list(SAMPLE_RATE_GRID),
            "epsilon_select": EPSILON_SELECT,
            "epsilon_weights": EPSILON_WEIGHTS,
            "k": K,
            "r": R,
            "t": T,
        }
        if (
            payload.get("status") != "running"
            or payload.get("seed_count") != seed_count
            or payload.get("replicate_seeds") != seeds
            or payload.get("rows") != rows
            or payload.get("features") != features
            or payload.get("grid") != expected_grid
        ):
            continue
        return payload
    raise ValueError("no compatible incomplete sweep checkpoint was found")


def run_sweep(seed_count=10, resume=False):
    if seed_count < 10:
        raise ValueError("the parameter sweep requires at least 10 replicate seeds")

    frame = load_adult(Path("benchmarks/data/adult.csv"))
    numeric_columns = [
        column for column in ("age", "education_num", "hours_per_week")
        if column in frame.columns
    ]
    categorical_columns = [
        column for column in ("sex", "workclass")
        if column in frame.columns
    ]
    feature_columns = numeric_columns + categorical_columns
    numeric_bounds = {
        column: PUBLIC_NUMERIC_BOUNDS[column] for column in numeric_columns
    }
    categorical_domains = {
        column: PUBLIC_CATEGORICAL_DOMAINS[column]
        for column in categorical_columns
    }
    schema = PublicSchema(
        tuple(
            NumericBound(
                column,
                *PUBLIC_NUMERIC_BOUNDS[column],
                True,
            )
            for column in numeric_columns
        ),
        tuple(
            CategoricalDomain(
                column,
                PUBLIC_CATEGORICAL_DOMAINS[column],
            )
            for column in categorical_columns
        ),
    )
    if resume:
        with psycopg.connect(ADMIN_DSN) as admin:
            registered_table_is_current = admin.execute(
                "SELECT EXISTS ("
                "SELECT 1 FROM dp_clara.datasets d "
                "JOIN pg_catalog.pg_class c "
                "ON c.oid=d.table_oid AND c.relname=d.table_name "
                "JOIN pg_catalog.pg_namespace n "
                "ON n.oid=c.relnamespace AND n.nspname=d.table_schema "
                "WHERE d.name='adult_experiment')"
            ).fetchone()[0]
        if not registered_table_is_current:
            raise RuntimeError(
                "cannot resume: the registered adult_experiment table is "
                "missing or changed"
            )
    else:
        prepare_experiment_database(
            frame,
            numeric_columns,
            categorical_columns,
            schema,
        )

    seeds = list(range(SEED_START, SEED_START + seed_count))
    expected_spend = seed_count * sum(
        total_epsilon(
            q,
            epsilon_run,
            EPSILON_SELECT,
            EPSILON_WEIGHTS,
            runs=R,
        )
        for epsilon_run in EPSILON_RUN_GRID
        for q in SAMPLE_RATE_GRID
    )
    if resume:
        payload = _load_resume_payload(
            seed_count,
            seeds,
            len(frame),
            feature_columns,
        )
    else:
        payload = {
            "status": "running",
            "data_source": "Adult Census UCI",
            "rows": len(frame),
            "features": feature_columns,
            "seed_count": seed_count,
            "replicate_seeds": seeds,
            "replicate_seed_semantics": (
                "Seeds control host-side baselines; DP fit randomness remains "
                "independent and OS-backed."
            ),
            "grid": {
                "epsilon_run": list(EPSILON_RUN_GRID),
                "q": list(SAMPLE_RATE_GRID),
                "epsilon_select": EPSILON_SELECT,
                "epsilon_weights": EPSILON_WEIGHTS,
                "k": K,
                "r": R,
                "t": T,
            },
            "expected_epsilon_spend": expected_spend,
            "results": [],
            "summary": [],
        }

    completed_tasks = {
        (
            result["epsilon_run"],
            result["q"],
            result["replicate_seed"],
        )
        for result in payload["results"]
    }
    if len(completed_tasks) != len(payload["results"]):
        raise ValueError("sweep checkpoint contains duplicate replicate results")
    all_tasks = [
        (epsilon_run, q, seed)
        for epsilon_run in EPSILON_RUN_GRID
        for q in SAMPLE_RATE_GRID
        for seed in seeds
    ]
    if not completed_tasks.issubset(set(all_tasks)):
        raise ValueError("sweep checkpoint contains an unexpected replicate")
    remaining_tasks = set(all_tasks) - completed_tasks
    expected_remaining_spend = sum(
        total_epsilon(q, epsilon_run, EPSILON_SELECT, EPSILON_WEIGHTS, runs=R)
        for epsilon_run, q, _ in remaining_tasks
    )
    with psycopg.connect(ADMIN_DSN) as admin:
        budget = admin.execute(
            "SELECT max_budget,spent FROM dp_clara.ledger "
            "WHERE username='dp_clara_client'"
        ).fetchone()
    if budget is None:
        raise RuntimeError("no privacy budget is configured for dp_clara_client")
    available = float(budget[0]) - float(budget[1])
    if expected_remaining_spend > available + 1e-12:
        raise RuntimeError(
            f"remaining sweep requires epsilon {expected_remaining_spend:.6f}, "
            f"but only {available:.6f} is available"
        )

    _persist(payload)
    client = DPClaraClient()

    for epsilon_run in EPSILON_RUN_GRID:
        for q in SAMPLE_RATE_GRID:
            for seed in seeds:
                if (epsilon_run, q, seed) in completed_tasks:
                    continue
                random_centers, random_weights = random_rows_background(
                    frame,
                    feature_columns,
                    k=K,
                    seed=seed,
                )
                no_noise_centers, no_noise_weights = fit_no_noise_clara(
                    frame,
                    numeric_bounds,
                    categorical_domains,
                    k=K,
                    r=R,
                    t=T,
                    q=q,
                    seed=seed,
                    integer_numeric=numeric_columns,
                )
                started = time.perf_counter()
                private_background = client.fit(
                    "adult_experiment",
                    k=K,
                    r=R,
                    t=T,
                    q=q,
                    eps_run=epsilon_run,
                    eps_select=EPSILON_SELECT,
                    eps_weights=EPSILON_WEIGHTS,
                )
                runtime = time.perf_counter() - started
                row = {
                    "epsilon_run": epsilon_run,
                    "q": q,
                    "replicate_seed": seed,
                    "epsilon_total": private_background.epsilon_spent,
                    "runtime_seconds": runtime,
                    "all_feature_gower_distortion": {
                        "Random rows": mean_gower_distortion(
                            frame,
                            random_centers,
                            numeric_bounds,
                            categorical_domains,
                        ),
                        "No-noise CLARA": mean_gower_distortion(
                            frame,
                            no_noise_centers,
                            numeric_bounds,
                            categorical_domains,
                        ),
                        "DP-CLARA": mean_gower_distortion(
                            frame,
                            private_background.centers,
                            numeric_bounds,
                            categorical_domains,
                        ),
                    },
                    "audit_id": private_background.audit_id,
                }
                payload["results"].append(row)
                payload["summary"] = _summary(payload["results"])
                _persist(payload)
                completed_tasks.add((epsilon_run, q, seed))
                print(
                    f"completed {len(payload['results'])}/"
                    f"{seed_count * len(EPSILON_RUN_GRID) * len(SAMPLE_RATE_GRID)} "
                    f"eps_run={epsilon_run} q={q} seed={seed} "
                    f"gower={row['all_feature_gower_distortion']['DP-CLARA']:.5f}",
                    flush=True,
                )

    payload["status"] = "completed"
    payload["summary"] = _summary(payload["results"])
    _persist(payload)
    _write_markdown(payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-count",
        type=int,
        default=10,
        help="replicate seeds per epsilon/q setting (minimum 10)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from the latest compatible incomplete sweep checkpoint",
    )
    args = parser.parse_args()
    payload = run_sweep(args.seed_count, resume=args.resume)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
