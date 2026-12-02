# DP-CLARA

DP-CLARA is a PostgreSQL-based prototype for generating a compact, weighted
background dataset for model explanations. The public fit API returns cluster
centers, weights, epsilon spend, and an audit ID; it does not return raw table
rows.

> **Prototype warning:** The fit uses OpenDP Laplace measurements for
> aggregate and weight releases and OpenDP noisy-max for candidate selection.
> Add/remove-one-row accounting is implemented and integration-tested, but the
> complete mechanism has not had an independent formal review. The reported
> epsilon is not a production certification.

## Architecture and data boundary

```text
Python client -- execute dp_clara.fit() --> PostgreSQL trusted zone
                                           | sample, assign, aggregate
                                           | reserve budget and audit
                                           v
                                      DP release only
                         centers, weights, epsilon, audit ID
```

- [`docker/`](./docker/) builds PostgreSQL 17 with PL/Python and OpenDP.
- [`sql/`](./sql/) initializes roles, ledger/audit tables, the fit entrypoint,
  and access control.
- [`src/dp_clara/`](./src/dp_clara/) contains public schema models and a client
  that returns centers, weights, epsilon spend, and audit ID.
- [`benchmarks/run_real_experiment.py`](./benchmarks/run_real_experiment.py)
  loads Adult Census data, runs a private fit, and evaluates random-row,
  no-noise, and DP backgrounds with mixed-feature distortion and KernelSHAP.

The fit function is `SECURITY DEFINER` with a fixed search path. It resolves
relations and columns through `pg_catalog` and quotes dynamic identifiers.
Administrators register approved base tables with
`dp_clara.register_dataset(name, schema, table, public_schema)`. The registry
stores the relation OID, its schema/name, and the public schema declaration;
registration is restricted to tables owned by `dp_clara_owner` and excludes
system/temporary schemas. `dp_clara.fit` accepts only a registered dataset
name, then verifies that its OID and identifiers still resolve to the approved
relation. The registry does not store a row count.

Registration and budget administration use the `dp_clara_admin` membership
role rather than a hardcoded login-name check. The approved owner role and
PostgreSQL administrator are members; the client is not.

The `dp_clara_client` role can execute the fit entrypoint but cannot select raw
data, the dataset registry, or ledger/audit tables, and cannot register
datasets. [`05_security.sql`](./sql/05_security.sql) also hides the catalog
statistics PostgreSQL normally exposes to every role: `pg_class.reltuples`,
`relpages`, and `relallvisible`, the `pg_stat_get_*` functions behind the
`pg_stat_*`/`pg_statio_*` views, and the `pg_*_size` functions. These are
granted back to `pg_read_all_stats`. Without this, a client could read the exact
row count and insert/delete counters, and detect single-row changes by
comparing them over time. Clients also lose the database `TEMPORARY`
privilege; only `dp_clara_owner` (the fit's security context) keeps it. A separate local-only, least-privilege `dp_clara_reserver` role
atomically reserves epsilon and commits the audit record before row-level
processing; that reservation remains if the client rolls back its transaction.

Public numeric bounds and categorical domains must be declared independently
of private rows. The Adult Census experiment uses fixed declared domains rather
than deriving ranges or categories from the observed data. For that experiment
the numeric bounds are age `[0,100]`, education number `[0,20]`, and hours per
week `[0,168]`.

The benchmark uses a host-side pandas copy to load and score the reference
clustering. Thus, raw rows stay inside PostgreSQL during the fit/release call,
but the benchmark workflow is not end-to-end zero-egress. The experiment
validates weighted `shap.KernelExplainer` backgrounds using all five
configured features. Its non-private baselines and fidelity metrics are
computed by the host-side benchmark and are not DP releases.

## Mechanisms and accounting

The stated neighboring relation is add/remove one row. Each candidate run
draws one `TABLESAMPLE BERNOULLI` sample and reuses it for its `t` refinement
iterations. Per-iteration epsilon is `epsilon_run / t`; the iterations compose
to `epsilon_run` on that sampled dataset. The implemented total is:

```text
epsilon_total =
    r * ln(1 + q_eff * (exp(epsilon_run) - 1))
    + (epsilon_select if r > 1 else 0)
    + epsilon_weights

q_eff = float4_floor(100 q) / 100 + 2^-32
```

`q_eff` is an upper bound on PostgreSQL's real BERNOULLI inclusion rate. The
sampler takes a float4 percentage and rounds it to a 32-bit hash cutoff. The
fit passes the largest float4 value not above `100 q` and charges for the
effective rate (`dp_clara.privacy.effective_sampling_rate`). The difference
from `q` is below `1e-6`.

The fit builds all OpenDP measurements before reserving budget. It charges
the epsilon their `.map()` calls report, and it refuses to run if any map
exceeds its allocation:

- The per-iteration joint aggregate vector has L1 sensitivity at most
  `1 + numeric_dimensions + categorical_dimensions` (Laplace).
- Candidate costs have L-infinity sensitivity at most 1, and adding or
  removing a row moves every candidate's cost in the same direction. Noisy
  max therefore uses OpenDP's monotonic L-infinity metric with scale
  `1/epsilon_select`. Earlier versions used the non-monotonic metric with
  scale `2/epsilon_select`, which doubled the selection noise for the same
  epsilon.
- The full-table cluster-count vector for weights has L1 sensitivity 1
  (Laplace).

Numeric sums and costs are aggregated as PostgreSQL `numeric`, which is exact,
so float summation order cannot inflate the sensitivity. Released centers are
clamped to the public bounds; `is_integer` centers are rounded to an integer
inside the bounds. This keeps every per-row Gower cost in `[0,1]`.

OpenDP 0.16.0 is pinned in the database image. The fit enables OpenDP's
`contrib` feature because that version gates `make_laplace` and
`make_noisy_max` behind it.

The SQL entrypoint rejects NULL parameters and values outside
`1 <= k <= 32`, `1 <= r <= 10`, and `1 <= t <= 50`; `q` must be in `(0,1]`.
Declared numeric columns must have a numeric SQL type, and this is checked
before budget is reserved, so no cast can fail on a particular row afterwards.
NULL numeric values map to the public midpoint, and NaN or infinite values
clamp to a bound. Each refinement iteration assigns and aggregates the sample
in one grouped query. The final pass computes every candidate's costs and
counts in one full-table scan, with ties going to the lowest center ID.
Per-call temporary tables get random names, live in `pg_temp`, and are
dropped before the function returns.

Known residual limitations:

- The sensitivity bounds are argued by hand. OpenDP calibrates the noise but
  does not compute the aggregates. Converting each exact `numeric` sum to
  float64 for OpenDP adds at most one rounding per coordinate.
- PostgreSQL's BERNOULLI sampler decides inclusion from a hash of the tuple
  position and a per-query seed drawn from `pg_prng`. It is not a
  cryptographic sampler.
- Fit duration grows with the sample size, about `q N`, so timing gives a
  coarse, non-private signal about table size.

These calculations are checked by the test suite but still need independent
review. Changes to sampling, sample reuse, sensitivity, or outputs require
rechecking the privacy accounting.

## Requirements

- Docker Desktop with Docker Compose
- Python 3.11+
- Python dependencies from `pyproject.toml`
- Internet access to download Adult Census data the first time (or a cached
  `benchmarks/data/adult.csv`)

Install the Python project:

```powershell
python -m pip install -e .
```

## Start PostgreSQL

From the repository root:

```powershell
docker compose -f docker/docker-compose.yml up -d --build
docker compose -f docker/docker-compose.yml ps
```

The database is `dp_clara`, exposed on host port `55433` on loopback only.
Initialization SQL is mounted into the PostgreSQL entrypoint directory and is
run when the database volume is first created.

The current [`docker/pg_hba.conf`](./docker/pg_hba.conf) uses peer
authentication for local Unix sockets with a narrow ident map for the
reservation role, and requires SCRAM for TCP. Unmapped local OS users are
rejected. The PostgreSQL port and Adminer (`http://127.0.0.1:8080`) are
loopback-bound, and the Adminer image is pinned by digest. The default database
credentials are development-only. **Do not reuse this configuration or the
credentials in production.**

Initialization SQL runs automatically only when the named database volume is
first created. Rebuilding the image does not reapply SQL changes to an
existing volume. To migrate an existing volume after changing these SQL files,
apply the scripts in order:

```powershell
docker compose -f docker/docker-compose.yml exec -T -u postgres postgres psql -U postgres -d dp_clara -v ON_ERROR_STOP=1 -f /docker-entrypoint-initdb.d/01_extensions_roles.sql
docker compose -f docker/docker-compose.yml exec -T -u postgres postgres psql -U postgres -d dp_clara -v ON_ERROR_STOP=1 -f /docker-entrypoint-initdb.d/02_dpclara_schema.sql
docker compose -f docker/docker-compose.yml exec -T -u postgres postgres psql -U postgres -d dp_clara -v ON_ERROR_STOP=1 -f /docker-entrypoint-initdb.d/03_public_api.sql
docker compose -f docker/docker-compose.yml exec -T -u postgres postgres psql -U postgres -d dp_clara -v ON_ERROR_STOP=1 -f /docker-entrypoint-initdb.d/04_dp_clara_fit.sql
docker compose -f docker/docker-compose.yml exec -T -u postgres postgres psql -U postgres -d dp_clara -v ON_ERROR_STOP=1 -f /docker-entrypoint-initdb.d/05_security.sql
```

`-u postgres` is required: local socket connections use peer authentication,
which maps only the `postgres` OS user. From Git Bash, set
`MSYS_NO_PATHCONV=1` so the container paths are not rewritten.

Volumes created before the registry stored `table_schema`/`table_name` also
need the one-off script in [`sql/migrations/`](./sql/migrations/), which
backfills those columns and removes the obsolete `row_count` column. It is
not part of initialization:

```powershell
docker compose -f docker/docker-compose.yml exec -T -u postgres postgres psql -U postgres -d dp_clara -v ON_ERROR_STOP=1 -f /docker-entrypoint-initdb.d/migrations/001_registry_identity_columns.sql
```

Recreating the volume is unnecessary and destructive; only do so when its data
can be discarded.

## Run the real-data experiment

```powershell
python benchmarks/run_real_experiment.py
```

The runner downloads Adult Census if needed, loads selected columns into
`public.adult_experiment`, configures a local privacy budget, and runs
DP-CLARA with `k=8`, `r=3`, `t=5`, and `q=0.1`. It compares the release with
random-row and no-noise CLARA baselines using Gower distortion across the five
configured features. It also compares KernelSHAP attributions from all three
backgrounds with a uniform 512-row reference background, for 16 held-out
instances and all five features. The two baselines and these evaluation
metrics are non-private host-side diagnostics, not database releases. The
runner writes the JSON results; run the plotting command below to regenerate
the chart. The Markdown analysis and report plus the retained PDF are checked
in as accompanying artifacts:

- [`benchmarks/results/real_experiment.json`](./benchmarks/results/real_experiment.json)
- [`benchmarks/results/real_experiment_analysis.md`](./benchmarks/results/real_experiment_analysis.md)
- [`benchmarks/results/real_experiment_analysis.png`](./benchmarks/results/real_experiment_analysis.png)
- [`benchmarks/results/final_report.md`](./benchmarks/results/final_report.md)
- [`benchmarks/results/final_report_registry.pdf`](./benchmarks/results/final_report_registry.pdf)

For a custom dataset, have an administrator load the table, transfer ownership
to `dp_clara_owner`, grant that role `SELECT`, and register the table with its
public schema. The client then supplies only the registered name:

```python
background = DPClaraClient().fit(
    "adult_experiment", k=8, r=3, t=5, q=0.1
)
```

Regenerate the chart from the saved JSON:

```powershell
python benchmarks/plot_real_result.py
```

The experiment is reproducible only in its dataset and configuration; random
sampling and DP noise make individual output centers vary between runs. The
numeric MSE remains a supplementary numeric-only KMeans comparison. The
KernelSHAP attribution RMSE/MAE/R² compares explanations with a uniform
reference background; it does not certify privacy or prediction quality.

### Latest saved run

The checked-in result files record one UCI Adult Census run with 32,561 rows,
`k=8`, `r=3`, `t=5`, and `q=0.1`. Its reported epsilon is `1.475695` and the
private fit took about 6.85 seconds. All-feature Gower distortion was
`0.0985` for DP-CLARA, `0.0761` for no-noise CLARA, and `0.0829` for random
rows. KernelSHAP attribution RMSE versus the reference was `0.0284`, `0.0085`,
and `0.0351`, respectively. This is one run, not a confidence interval or a
privacy certification.

This run uses the current mechanism: monotonic noisy-max selection, a single
grouped query per refinement iteration, and one full-table pass. The previous
run under the old mechanism took 29.72 seconds, with Gower distortion `0.0971`
and KernelSHAP RMSE `0.0138` for DP-CLARA. A second run under the current
mechanism gave RMSE `0.0127`, so single-run fidelity varies widely; use the
sweep below for utility trends.

## Multi-seed ε/q sweep

Run the small four-setting grid with at least 10 replicate seeds per setting:

```powershell
python benchmarks/run_parameter_sweep.py --seed-count 10
python benchmarks/plot_parameter_sweep.py
```

The grid is `epsilon_run={0.5, 1.0}` and `q={0.05, 0.1}`, holding
`k=8`, `r=3`, `t=5`, selection epsilon, and weight epsilon fixed. Ten seeds
per setting charged `50.072891` composed epsilon across 40 fits. The recorded
DP-CLARA mean Gower distortion ranged from `0.12824` at
`epsilon_run=0.5,q=0.05` to `0.09058` at `epsilon_run=1.0,q=0.1`, and mean
fit time was 3.6–5.3 seconds; see the
summary table and chart below. The runner checks the available ledger budget
before starting and saves incremental JSON results with each audit ID.
Replicate seeds control only host-side baselines; PostgreSQL uses independent
OS-backed randomness for DP noise. The sweep scores Gower distortion and
runtime; KernelSHAP fidelity remains the separate single-run evaluation above.
If a run is interrupted, resume from its latest compatible checkpoint without
repeating completed fits:

```powershell
python benchmarks/run_parameter_sweep.py --seed-count 10 --resume
```

Resume requires the same registered `adult_experiment` relation to remain
intact; it validates the stored relation identity and does not reload the table.

Outputs are
[`real_experiment_sweep.json`](./benchmarks/results/real_experiment_sweep.json),
[`real_experiment_sweep.md`](./benchmarks/results/real_experiment_sweep.md),
and [`real_experiment_sweep.png`](./benchmarks/results/real_experiment_sweep.png).
The current sweep ran in one pass. All 40 audit records reference the same
relation OID, and their charges sum to the reported total.

Before rerunning, back up `benchmarks/results/`, because both runners
overwrite their outputs. Run `pytest` first: it resets the client ledger, and
the sweep alone needs about 50 of the 100 epsilon cap. The database's DP
noise uses OS randomness, so DP-CLARA numbers change between reruns; only the
seeded baselines reproduce exactly.

The short add/remove-one-row review is in
[`neighbour_audit.md`](./benchmarks/results/neighbour_audit.md). It documents
the tested sensitivity bounds and remaining proof limitations; it is not a
formal privacy certification.

## Inspect PostgreSQL

Open an administrative psql shell:

```powershell
docker compose -f docker/docker-compose.yml exec -u postgres postgres psql -U postgres -d dp_clara
```

Then inspect the data and bookkeeping:

```sql
\dt public.*
\dt dp_clara.*
SELECT * FROM public.adult_experiment LIMIT 10;
SELECT name,table_schema,table_name,schema_json FROM dp_clara.datasets;
SELECT * FROM dp_clara.ledger;
SELECT * FROM dp_clara.audit;
```

The raw table and privacy tables are intended for administrative inspection.
The `dp_clara_client` role is not supposed to read them directly.

## Tests

```powershell
pytest -q
```

The current suite contains 33 unit and PostgreSQL integration checks for
accounting, effective BERNOULLI sampling rates, add/remove contribution
bounds, OpenDP privacy maps, parameter caps, registered-dataset access
restrictions, catalog row-count/size hiding, negative bounds, numeric-typed
columns, NULL/NaN/out-of-domain values, quoted categories, pre-reservation
type checks, temporary-table cleanup, rollback persistence, budget exhaustion,
concurrent reservations, weighted KernelSHAP baseline evaluation, and sweep
summary/resume behavior.

Integration tests skip when PostgreSQL is unreachable, and pytest prints the
skip reason. Set `DP_CLARA_REQUIRE_DB=1` to make an unreachable database fail
the run instead. The integration fixture resets the `dp_clara_client` ledger to
`max_budget=100, spent=0` before each test, so do not run the suite against a
ledger whose spend you need to keep.

## Stop PostgreSQL

```powershell
docker compose -f docker/docker-compose.yml down
```

The named Docker volume is retained by this command. To also erase the local
database contents, use `docker compose -f docker/docker-compose.yml down -v`.
