# Add/remove neighbour audit

## Scope and relationship

The declared relationship is add/remove-one-row: neighbouring tables differ
by exactly one record. This audit checks the code paths and contribution
bounds for that relationship; it is not a formal privacy proof.

## Findings

- The fit validates registered table identity and public schema before
  reserving budget. The reservation and audit insert commit independently
  before sampling or row-level work.
- Numeric contributions are clamped to public bounds and normalized to
  `[0,1]`. A row is assigned to exactly one center; ties go to the lower
  center ID. The assignment query now scans the sampled table once and uses a
  lateral `VALUES` list to choose the nearest center.
- A representative `EXPLAIN ANALYZE` showed one sequential scan of the sampled
  rows, followed by the lateral nearest-center lookup for each row.
- For `d` declared features, a row changes at most one count, `n` normalized
  numeric sums, and one indicator per categorical dimension. The joint
  aggregate-vector L1 sensitivity is therefore bounded by `1 + d`.
- Each candidate's per-row Gower cost is in `[0,1]`, so the candidate-cost
  vector has L-infinity sensitivity at most `1`. This relies on released
  centers staying inside the public bounds, so centers are clamped, and
  `is_integer` centers are rounded to an integer inside the bounds.
- Adding or removing a row moves every candidate's cost in the same
  direction, so the cost vector is monotonic. Noisy max uses OpenDP's
  monotonic L-infinity metric with scale `1/epsilon_select`.
- Numeric sums and costs are accumulated as exact PostgreSQL `numeric`
  values. A single float64 rounding per coordinate remains when the values
  are passed to OpenDP.
- The full-table weight vector receives one unit-count contribution per row,
  giving L1 sensitivity `1`.
- The mechanism uses one Bernoulli sample per candidate run, reuses it for
  the refinement steps, and composes selection and weights. Amplification
  uses an upper bound `q_eff` on PostgreSQL's real inclusion rate, which
  accounts for the float4 percentage and the 32-bit hash cutoff. The fit
  charges the epsilon reported by each OpenDP measurement's `.map()` and
  refuses to run if a map exceeds its allocation.
- Declared numeric columns must have a numeric SQL type, checked before
  budget is reserved, so no cast can fail on a particular row afterwards.
- The client cannot read catalog row counts, relation sizes, or tuple
  counters. Otherwise these would release N and single-row changes outside
  the mechanism.

For the experiment schema (`3` numeric and `2` categorical dimensions), the
aggregate sensitivity bound is `6`. The focused test
`test_add_remove_neighbor_contributions_respect_declared_sensitivities`
checks an added mixed-type row against aggregate, cost, and weight bounds.
PostgreSQL integration tests exercise the registered fit, privacy-map
assertions, budget reservation, and client restrictions.

## Limitations

This is a bounded code audit plus targeted tests, not a proof of the complete
adaptive mechanism. In particular, OpenDP's enabled `contrib` feature and
the end-to-end add/remove-one-row accounting still need independent review.
The benchmark's host-side baselines and utility measurements are not
differentially private.
