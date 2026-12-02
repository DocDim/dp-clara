# DP-CLARA epsilon and sample-rate sweep

- Dataset: UCI Adult Census (32,561 rows).
- Replicates per setting: 10.
- Grid: `epsilon_run=(0.5, 1.0)`, `q=(0.05, 0.1)`.
- Fixed parameters: `k=8`, `r=3`, `t=5`, `epsilon_select=0.5`, `epsilon_weights=0.5`.
- Each replicate seed controls host-side random-row and no-noise baselines. The database uses independent OS-backed randomness and does not accept or reuse those seeds.
- Scores are all-feature mean nearest-center Gower distortion; host-side baseline scores are non-private diagnostics.

| `epsilon_run` | `q` | Epsilon per fit | Replicates | Random rows mean (SD) | No-noise mean (SD) | DP-CLARA mean (SD) | DP runtime mean (SD), s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.05 | 1.09576 | 10 | 0.09286 (0.00641) | 0.07649 (0.00345) | 0.12284 (0.00873) | 35.51 (5.02) |
| 0.50 | 0.10 | 1.18856 | 10 | 0.09286 (0.00641) | 0.07454 (0.00176) | 0.10588 (0.00460) | 47.60 (11.02) |
| 1.00 | 0.05 | 1.24727 | 10 | 0.09286 (0.00641) | 0.07649 (0.00345) | 0.10413 (0.00442) | 34.81 (3.25) |
| 1.00 | 0.10 | 1.47570 | 10 | 0.09286 (0.00641) | 0.07454 (0.00176) | 0.09379 (0.00476) | 33.17 (2.87) |

The epsilon column is the composed charge for one fit. Each row of the JSON contains its own audit ID and replicate seed. The seed labels do not seed DP noise.

This is a small empirical utility sweep, not a privacy proof or a formal certification. The 10-or-more-seed variability includes independent DP randomness and deterministic host-side baselines.
