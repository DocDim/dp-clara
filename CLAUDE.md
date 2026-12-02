# DP-CLARA

Private in-database clustering for KernelSHAP.

## Trust boundary

- PostgreSQL is the trusted zone.
- Raw rows stay in PostgreSQL.
- `dp_clara_client` can execute public entrypoints only.
- Raw and ledger tables are not visible to the client.
- Dynamic table and column identifiers are resolved in `pg_catalog`.
- Only centers, weights, epsilon, and audit metadata leave PostgreSQL.

## Privacy invariants

- Bounds and category domains are public declarations.
- Clamp numeric values before distance and aggregation.
- Use BERNOULLI TABLESAMPLE.
- Reserve epsilon atomically before data access.
- Production noise must use floating-point-safe vetted OpenDP primitives.
- In a prototype fallback, document and isolate any non-OpenDP sampler.

## Commands

```bash
docker compose -f docker/docker-compose.yml up -d --build
pytest -q
docker compose -f docker/docker-compose.yml down
```
