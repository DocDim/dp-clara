# DP-CLARA: Implementation and Feasibility Report

## Executive summary

DP-CLARA now implements a database-side clustering release using OpenDP
Laplace measurements for aggregate updates and released weights, and OpenDP
noisy-max for candidate selection. Budget reservation is committed separately
before row-level work. Integration tests exercise the restricted client,
accounting, rollback, exhaustion, and concurrent calls.

The implementation is a working prototype, not a production certification.
The complete mechanism still needs independent privacy review, and the
benchmark is not an end-to-end zero-egress workflow: Python loads and scores
the Adult dataset outside PostgreSQL for ingestion and utility comparison.
The benchmark includes random-row and no-noise baselines and evaluates
KernelSHAP attributions over all five features configured in the database
schema.

![DP-CLARA architecture](./architecture.svg)

![Adult Census experiment metrics](./real_experiment_analysis.png)

## Architecture and implementation

| Component | Implementation |
|---|---|
| Trusted data processing | PostgreSQL 17 with PL/Python; raw rows are read by `dp_clara.fit()` and are not returned by the fit API. |
| Dataset allowlist | Members of `dp_clara_admin` register approved `dp_clara_owner` base tables and their public schema. The client calls `fit` by registered dataset name; relation OID and stored identifiers must still match. |
| Public declarations | Numeric bounds and categorical domains are passed as public schema metadata. The experiment uses fixed declared domains, not data-derived extrema/categories. |
| Sampling and clustering | Each candidate run draws one `TABLESAMPLE BERNOULLI` sample and reuses it for its `T` noisy refinement steps. Each sampled row is assigned in one table scan using a lateral nearest-center lookup, with ties resolved by center ID. Numeric values are clamped to public bounds. |
| Aggregate updates | One OpenDP Laplace measurement releases the entire per-step count/sum/histogram vector. |
| Candidate selection | OpenDP `make_noisy_max` selects among candidate costs computed inside PostgreSQL. |
| Released weights | A joint OpenDP Laplace measurement is applied to the full-table cluster-count vector; nonnegative clipping and normalization are post-processing. |
| Budget and audit | The least-privilege `dp_clara_reserver` role atomically locks and updates the ledger and inserts an audit row before row-level processing. Peer/ident authentication maps only the container `postgres` OS identity to the local reservation and admin database roles. The independent commit persists if the client later rolls back. |
| Client permissions | The client can execute the fit entrypoint but cannot register datasets or select raw data, registry, ledger, or audit tables. |

The PostgreSQL image uses OpenDP 0.16.0 and enables its `contrib` feature for
the mechanisms in use. `dp_clara.register_dataset` is restricted through the
`dp_clara_admin` membership role,
rejects system/temporary schemas, and records the public schema without a row
count. The fit function resolves the registered relation through `pg_catalog`,
checks its OID, schema, name, and owner, validates columns, quotes identifiers,
and uses parameterized values for registry and reservation operations.
The SQL entrypoint caps `k` at 32 and `R` at 10 (and `T` at 50) to bound
resource use.

### Representative mechanism calls

The aggregate vector has one count, one normalized contribution per numeric
column, and at most one category indicator per categorical column for each
cluster. Under add/remove-one-row adjacency, its L1 sensitivity is at most
`1 + numeric_dimensions + categorical_dimensions`.

```python
measurement = make_laplace(
    vector_domain(atom_domain(T="f64", nan=False), size=length),
    l1_distance(T="f64"),
    float(1 + dimensions) / (epsilon_run / iterations),
)
noisy_stats = measurement(exact_stats)
```

Candidate selection uses the bounded per-row distance score:

```python
selection = make_noisy_max(
    vector_domain(atom_domain(T="f64", nan=False), size=candidate_count),
    linf_distance(T="f64"),
    max_divergence(),
    2.0 / epsilon_select,
)
winner = selection(negative_candidate_costs)
```

## Privacy accounting implemented

The stated neighboring relation is add/remove one row. Each candidate run
reuses its one Bernoulli sample for all refinement iterations, so the
per-iteration budget `epsilon_run / T` composes to `epsilon_run` on that
sampled dataset. Poisson sampling amplification is then applied once per run:

```text
epsilon_run_amplified = ln(1 + q * (exp(epsilon_run) - 1))
epsilon_total = R * epsilon_run_amplified
                + (epsilon_select if R > 1 else 0)
                + epsilon_weights
```

Candidate costs have L-infinity sensitivity at most 1 because adding or
removing one row changes each candidate's summed per-row cost by at most 1.
The full-table count vector used for weights has L1 sensitivity 1 because
tie-breaking assigns each row to exactly one center. Repeated runs, selection,
and weights are sequentially composed.

Post-processing (clamping/rounding centers, clipping negative noisy counts,
and normalizing weights) does not add privacy cost. Privacy domains and vector
dimensions are based on public declarations; private sample or table sizes are
not used to configure noise domains.

This accounting is implemented in both SQL and Python and checked by
integration tests. It has not been independently certified; any change to
sampling, reuse of samples, sensitivity, or release behavior requires
revisiting the calculation.

### Add/remove neighbour audit

The short audit in [`neighbour_audit.md`](./neighbour_audit.md) checks the
one-row contribution bounds and maps them to aggregate, candidate-selection,
and weight sensitivities. The added-row sensitivity test covers a mixed
numeric/categorical row; the SQL integration suite verifies execution and
accounting. This is targeted evidence, not a proof of the complete adaptive
mechanism.

## Adult Census experiment

The experiment used the UCI Adult Census data (32,561 rows), three numeric
features (`age`, `education_num`, `hours_per_week`), and two categorical
features (`sex`, `workclass`). These are all features in the configured
DP-CLARA schema; `income` is the prediction target, not a background feature.
Public numeric ranges were declared as `[0,100]`, `[0,20]`, and `[0,168]`;
public categorical domains were declared in the benchmark source.

| Setting | Value |
|---|---:|
| Centers (`k`) | 8 |
| Candidate runs (`R`) | 3 |
| Refinement iterations (`T`) | 5 |
| Bernoulli sampling rate (`q`) | 0.1 |
| Per-run epsilon | 1.0 |
| Selection epsilon | 0.5 |
| Weight epsilon | 0.5 |
| Composed epsilon | 1.475695 |
| Runtime | 8.42 seconds |

| Background | Privacy | All-feature mean Gower distance |
|---|---|---:|
| Random rows | Non-private host-side baseline | 0.08292 |
| No-noise CLARA | Non-private host-side baseline | 0.07611 |
| DP-CLARA | DP SQL release | 0.09152 |

| KernelSHAP background | Attribution RMSE | Attribution MAE | Attribution R² |
|---|---:|---:|---:|
| Random rows | 0.03513 | 0.02631 | 0.8353 |
| No-noise CLARA | 0.00846 | 0.00701 | 0.9905 |
| DP-CLARA | 0.01266 | 0.01062 | 0.9786 |

KernelSHAP used a logistic-regression classifier for the Adult `income` target,
trained on an 80% training split using these five features. Scores compare
attributions for 16 held-out instances against KernelSHAP computed with a
uniform 512-row sample from the training split as reference. Each baseline
uses its own background; DP-CLARA's center weights are passed through SHAP's
weighted background representation. The score therefore measures attribution
agreement with that finite reference background, not global model accuracy or
an intrinsic correctness guarantee.

The no-noise CLARA and random-row baselines use host-side Adult records and
are explicitly non-private. Utility and KernelSHAP metrics are also host-side
diagnostics, outside the DP release and not protected by the recorded epsilon.
The numeric-only KMeans reference remains supplementary: 60.73 for KMeans and
169.93 for the DP centers in this run. The private fit's composed epsilon was
1.475695. Audit ID: `f9a2dd93-e13b-4fad-aaf5-b3fda3d9beac`.

Raw metrics are saved in [`real_experiment.json`](./real_experiment.json), and
the graph and interpretation are in
[`real_experiment_analysis.png`](./real_experiment_analysis.png) and
[`real_experiment_analysis.md`](./real_experiment_analysis.md).

## Multi-seed epsilon/sample-rate sweep

The follow-up sweep completed 40 private fits: 10 replicates at each
`epsilon_run`/`q` setting, with `k=8`, `r=3`, `t=5`, selection epsilon `0.5`,
and weight epsilon `0.5`. The four-setting grid charged
`50.072891` epsilon in total, confirmed by summing the 40 corresponding audit
records. The replicate seeds control only the host-side baselines; DP noise
remains independently OS-backed.

| `epsilon_run` | `q` | Epsilon per fit | Replicates | Random rows Gower (mean ± SD) | No-noise Gower (mean ± SD) | DP-CLARA Gower (mean ± SD) | DP runtime (mean ± SD), s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.05 | 1.09576 | 10 | 0.09286 ± 0.00641 | 0.07649 ± 0.00345 | 0.12284 ± 0.00873 | 35.51 ± 5.02 |
| 0.50 | 0.10 | 1.18856 | 10 | 0.09286 ± 0.00641 | 0.07454 ± 0.00176 | 0.10588 ± 0.00460 | 47.60 ± 11.02 |
| 1.00 | 0.05 | 1.24727 | 10 | 0.09286 ± 0.00641 | 0.07649 ± 0.00345 | 0.10413 ± 0.00442 | 34.81 ± 3.25 |
| 1.00 | 0.10 | 1.47570 | 10 | 0.09286 ± 0.00641 | 0.07454 ± 0.00176 | 0.09379 ± 0.00476 | 33.17 ± 2.87 |

![Multi-seed epsilon and sample-rate sweep](./real_experiment_sweep.png)

Per-fit scores and audit IDs are in
[`real_experiment_sweep.json`](./real_experiment_sweep.json); the rendered
summary and chart are in [`real_experiment_sweep.md`](./real_experiment_sweep.md)
and [`real_experiment_sweep.png`](./real_experiment_sweep.png).

Across these settings, higher epsilon and the larger sampling rate generally
reduced DP-CLARA's mean Gower distortion. At the highest setting it approached
the random-row baseline, while the no-noise CLARA baseline remained lower.
This is empirical utility evidence, not a privacy proof. KernelSHAP fidelity
was evaluated across all five features in the single-run experiment above;
it was not repeated for each sweep replicate or setting.

The sweep was resumed after Windows denied an atomic checkpoint replacement.
The resume preparation reloaded the same cached Adult data and public schema,
so the evaluated dataset contents were unchanged. The first 11 audit records
refer to relation OID `19288`; the remaining 29 refer to OID `20303`, the
current registered relation. All 40 audit IDs and their epsilon charges were
verified. The runner's resume path has since been changed to preserve and
validate the registered relation instead of reloading it.

## Verification completed

The full suite passed **21 tests**, covering:

- the SQL/Python accounting agreement and aggregate sensitivity helper;
- role denial for raw-table, registry, and ledger reads, plus successful
  registered-dataset fit;
- administrator registration metadata and removal of the old row-count field;
- rejection of unregistered datasets before spending budget;
- single-run selection-budget behavior;
- budget/audit persistence after explicit client rollback;
- budget exhaustion without a new audit or spend; and
- concurrent calls respecting the serialized budget cap;
- the `k`/`R` resource caps and OpenDP privacy-map assertions; and
- weighted KernelSHAP compatibility and the numeric/categorical baseline path;
- incremental sweep summaries, resume checkpoint selection, and the 10-seed
  minimum; and
- add/remove neighbour contribution bounds.

## Remaining gaps before production

1. **Independent privacy proof and review.** Verify the complete
   add/remove-row proof, OpenDP primitive assumptions, SQL assignment/tie
   behavior, all output channels, and the exact installed versions.
2. **Operational hardening.** Replace development credentials with a reviewed
   deployment configuration; add secrets management, monitoring,
   backup/recovery, and explicit role provisioning. The peer authentication
   policy is configured for this prototype but still needs deployment review.
3. **End-to-end data boundary.** The fit API keeps raw rows inside PostgreSQL,
   but the benchmark's Python ingestion and reference metric operate on a
   host-side copy.
4. **Benchmark generalization.** The multi-seed sweep reports Gower distortion
   and runtime, but KernelSHAP fidelity remains a single-model, single-seed,
   single-setting result. Repeat the KernelSHAP evaluation across seeds,
   epsilon/sample-rate settings, reference-background sizes, and richer
   feature sets; report confidence summaries.

## Conclusion

The project now demonstrates a real, executable in-database DP mechanism and
budget workflow rather than only an architecture sketch. The 40-fit sweep
shows the expected utility trend across its small epsilon/sample-rate grid,
with all 40 audit charges verified against their recorded fit results. The
one-run KernelSHAP evaluation remains a limited fidelity result, not a
confidence estimate. The
implementation is a promising prototype; it should not be represented as
production-certified differential privacy until independent mechanism and
deployment reviews are complete.

## Reproduce

```powershell
docker compose -f docker/docker-compose.yml up -d --build
python benchmarks/run_real_experiment.py
python benchmarks/plot_real_result.py
python benchmarks/run_parameter_sweep.py --seed-count 10
python benchmarks/plot_parameter_sweep.py
pytest -q
```
