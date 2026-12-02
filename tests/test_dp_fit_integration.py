import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import psycopg
import pytest

from src.dp_clara.client import DPClaraClient
from src.dp_clara.schema import CategoricalDomain, NumericBound, PublicSchema
from src.dp_clara.privacy import total_epsilon


ADMIN_DSN = os.environ.get(
    "DP_CLARA_ADMIN_DSN",
    "postgresql://postgres:postgres@127.0.0.1:55433/dp_clara",
)
CLIENT_DSN = os.environ.get(
    "DP_CLARA_CLIENT_DSN",
    "postgresql://dp_clara_client:dp_clara_client@127.0.0.1:55433/dp_clara",
)


def _register(cursor, table, schema):
    cursor.execute(f"ALTER TABLE public.{table} OWNER TO dp_clara_owner")
    cursor.execute(f"GRANT SELECT ON public.{table} TO dp_clara_owner")
    cursor.execute(
        "SELECT dp_clara.register_dataset(%s,%s,%s,%s::jsonb)",
        (table, "public", table, schema.to_json()),
    )


def _client_ledger():
    with psycopg.connect(ADMIN_DSN) as admin:
        return admin.execute(
            "SELECT spent,(SELECT count(*) FROM dp_clara.audit "
            "WHERE username='dp_clara_client') FROM dp_clara.ledger "
            "WHERE username='dp_clara_client'"
        ).fetchone()


@pytest.fixture(scope="module")
def database():
    try:
        connection = psycopg.connect(ADMIN_DSN, autocommit=True)
    except psycopg.OperationalError as error:
        if os.environ.get("DP_CLARA_REQUIRE_DB"):
            pytest.fail(f"PostgreSQL integration database unavailable: {error}")
        pytest.skip(f"PostgreSQL integration database unavailable: {error}")
    with connection:
        with connection.cursor() as cursor:
            # Negative bounds, a numeric-typed column, NULL/NaN/huge values,
            # out-of-domain categories, and a category containing a quote.
            cursor.execute("DROP TABLE IF EXISTS public.dp_edge_test")
            cursor.execute(
                "CREATE TABLE public.dp_edge_test("
                "temperature double precision, score numeric, label text)"
            )
            cursor.execute(
                "INSERT INTO public.dp_edge_test "
                "SELECT (i - 100)::double precision / 4, "
                "-(i % 7)::numeric / 2, "
                "(ARRAY['a','b','it''s','zzz'])[1 + i % 4] "
                "FROM generate_series(1,200) AS i"
            )
            cursor.execute(
                "INSERT INTO public.dp_edge_test VALUES "
                "(NULL, NULL, NULL), ('NaN', 'NaN', 'a'), "
                "('Infinity', 1e400, 'b'), ('-Infinity', -1e400, 'it''s')"
            )
            _register(
                cursor,
                "dp_edge_test",
                PublicSchema(
                    numeric=(
                        NumericBound("temperature", -10.5, 10.5, True),
                        NumericBound("score", -3.0, -1.0),
                    ),
                    categorical=(CategoricalDomain("label", ("a", "b", "it's")),),
                ),
            )
            cursor.execute("DROP TABLE IF EXISTS public.dp_bad_type_test")
            cursor.execute("CREATE TABLE public.dp_bad_type_test(value text)")
            cursor.execute("INSERT INTO public.dp_bad_type_test VALUES ('1'), ('x')")
            _register(
                cursor,
                "dp_bad_type_test",
                PublicSchema(numeric=(NumericBound("value", 0.0, 10.0),), categorical=()),
            )
        with connection.cursor() as cursor:
            cursor.execute("DROP TABLE IF EXISTS public.dp_privacy_test")
            cursor.execute(
                "CREATE TABLE public.dp_privacy_test(age double precision, group_name text)"
            )
            cursor.execute(
                "INSERT INTO public.dp_privacy_test "
                "SELECT i::double precision, "
                "CASE WHEN i % 2 = 0 THEN 'even' ELSE 'odd' END "
                "FROM generate_series(1,200) AS i"
            )
            cursor.execute(
                "ALTER TABLE public.dp_privacy_test OWNER TO dp_clara_owner"
            )
            cursor.execute(
                "GRANT SELECT ON public.dp_privacy_test TO dp_clara_owner"
            )
            test_schema = PublicSchema(
                numeric=(NumericBound("age", 0.0, 200.0),),
                categorical=(CategoricalDomain("group_name", ("even", "odd")),),
            )
            cursor.execute(
                "SELECT dp_clara.register_dataset(%s,%s,%s,%s::jsonb)",
                ("dp_privacy_test", "public", "dp_privacy_test", test_schema.to_json()),
            )
            cursor.execute(
                "INSERT INTO dp_clara.ledger(username,max_budget,spent) "
                "VALUES ('dp_clara_client',100.0,0.0) "
                "ON CONFLICT(username) DO UPDATE "
                "SET max_budget=100.0,spent=0.0"
            )
    try:
        yield
    finally:
        connection.close()


@pytest.fixture(autouse=True)
def fresh_ledger(database):
    # Every test starts from the same ledger state, so test order is irrelevant.
    with psycopg.connect(ADMIN_DSN, autocommit=True) as admin:
        admin.execute(
            "UPDATE dp_clara.ledger SET max_budget=100.0,spent=0.0 "
            "WHERE username='dp_clara_client'"
        )


def test_private_fit_uses_composed_mechanisms_and_restricted_client(database):
    with psycopg.connect(CLIENT_DSN, autocommit=True) as client_connection:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            client_connection.execute("SELECT * FROM public.dp_privacy_test")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            client_connection.execute("SELECT * FROM dp_clara.ledger")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            client_connection.execute("SELECT * FROM dp_clara.datasets")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            client_connection.execute(
                "SELECT dp_clara.register_dataset(%s,%s,%s,%s::jsonb)",
                ("client_dataset", "public", "dp_privacy_test", "{}"),
            )

    result = DPClaraClient(CLIENT_DSN).fit(
        "dp_privacy_test",
        k=2,
        r=2,
        t=2,
        q=0.5,
        eps_run=0.8,
        eps_select=0.4,
        eps_weights=0.3,
    )
    expected_epsilon = total_epsilon(0.5, 0.8, 0.4, 0.3, runs=2)
    centers, weights = result.to_shap()
    assert centers.shape == (2, 2)
    assert weights.shape == (2,)
    assert np.isfinite(centers[:, 0].astype(float)).all()
    assert np.all((centers[:, 0].astype(float) >= 0.0) & (centers[:, 0].astype(float) <= 200.0))
    assert set(centers[:, 1]).issubset({"even", "odd"})
    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= 0.0)
    assert result.epsilon_spent == pytest.approx(expected_epsilon)
    assert result.audit_id

    with psycopg.connect(ADMIN_DSN) as admin:
        with admin.cursor() as cursor:
            cursor.execute(
                "SELECT spent FROM dp_clara.ledger WHERE username='dp_clara_client'"
            )
            assert cursor.fetchone()[0] == pytest.approx(expected_epsilon)
            cursor.execute(
                "SELECT count(*) FROM dp_clara.audit "
                "WHERE audit_id=%s::uuid",
                (result.audit_id,),
            )
            assert cursor.fetchone()[0] == 1


def test_registry_keeps_approved_metadata_without_row_count(database):
    with psycopg.connect(ADMIN_DSN) as admin:
        with admin.cursor() as cursor:
            cursor.execute(
                "SELECT table_schema,table_name,schema_json::text "
                "FROM dp_clara.datasets WHERE name='dp_privacy_test'"
            )
            table_schema, table_name, schema_json = cursor.fetchone()
            assert table_schema == "public"
            assert table_name == "dp_privacy_test"
            assert '"age"' in schema_json
            cursor.execute(
                "SELECT count(*) FROM information_schema.columns "
                "WHERE table_schema='dp_clara' AND table_name='datasets' "
                "AND column_name='row_count'"
            )
            assert cursor.fetchone()[0] == 0


def test_fit_rejects_unregistered_dataset_without_spending_budget(database):
    with psycopg.connect(ADMIN_DSN) as admin:
        with admin.cursor() as cursor:
            cursor.execute(
                "SELECT spent,(SELECT count(*) FROM dp_clara.audit "
                "WHERE username='dp_clara_client') FROM dp_clara.ledger "
                "WHERE username='dp_clara_client'"
            )
            spent_before, audits_before = cursor.fetchone()

    with pytest.raises(
        psycopg.errors.InternalError_, match="unknown or unregistered dataset"
    ):
        DPClaraClient(CLIENT_DSN).fit(
            "not_registered",
            k=2,
            r=1,
            t=1,
            q=1.0,
            eps_run=0.5,
            eps_select=0.0,
            eps_weights=0.25,
        )

    with psycopg.connect(ADMIN_DSN) as admin:
        with admin.cursor() as cursor:
            cursor.execute(
                "SELECT spent,(SELECT count(*) FROM dp_clara.audit "
                "WHERE username='dp_clara_client') FROM dp_clara.ledger "
                "WHERE username='dp_clara_client'"
            )
            spent_after, audits_after = cursor.fetchone()
    assert spent_after == pytest.approx(spent_before)
    assert audits_after == audits_before


@pytest.mark.parametrize(("k", "r"), [(33, 1), (1, 11)])
def test_fit_enforces_resource_caps(database, k, r):
    with pytest.raises(psycopg.errors.InternalError_, match="fit parameters exceed limits"):
        DPClaraClient(CLIENT_DSN).fit(
            "dp_privacy_test",
            k=k,
            r=r,
            t=1,
            q=0.5,
            eps_run=0.5,
            eps_select=0.4,
            eps_weights=0.25,
        )


def test_opendp_measurement_maps_match_allocated_epsilon(database):
    with psycopg.connect(ADMIN_DSN) as admin:
        admin.execute(
            """
            DO $opendp$
            import math
            from opendp.mod import enable_features
            enable_features("contrib")
            from opendp.domains import atom_domain, vector_domain
            from opendp.metrics import l1_distance, linf_distance
            from opendp.measures import max_divergence
            from opendp.measurements import make_laplace, make_noisy_max

            aggregate = make_laplace(
                vector_domain(atom_domain(T="f64", nan=False), size=3),
                l1_distance(T="f64"),
                6.0 / 0.4,
            )
            selection = make_noisy_max(
                vector_domain(atom_domain(T="f64", nan=False), size=3),
                linf_distance(T="f64", monotonic=True),
                max_divergence(),
                1.0 / 0.4,
            )
            weights = make_laplace(
                vector_domain(atom_domain(T="f64", nan=False), size=2),
                l1_distance(T="f64"),
                1.0 / 0.3,
            )
            assert math.isclose(aggregate.map(6.0), 0.4, rel_tol=1e-12)
            assert math.isclose(selection.map(1.0), 0.4, rel_tol=1e-12)
            assert math.isclose(weights.map(1.0), 0.3, rel_tol=1e-12)
            $opendp$ LANGUAGE plpython3u
            """
        )


def test_single_run_does_not_charge_selection_epsilon(database):
    result = DPClaraClient(CLIENT_DSN).fit(
        "dp_privacy_test",
        k=2,
        r=1,
        t=1,
        q=1.0,
        eps_run=0.5,
        eps_select=0.0,
        eps_weights=0.25,
    )
    assert result.epsilon_spent == pytest.approx(0.75)


def test_budget_reservation_survives_client_rollback(database):
    expected_epsilon = total_epsilon(0.5, 0.8, 0.4, 0.3, runs=2)
    with psycopg.connect(ADMIN_DSN) as admin:
        with admin.cursor() as cursor:
            cursor.execute(
                "SELECT spent FROM dp_clara.ledger WHERE username='dp_clara_client'"
            )
            spent_before = float(cursor.fetchone()[0])

    connection = psycopg.connect(CLIENT_DSN)
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT dp_clara.fit(%s,%s,%s,%s,%s,%s,%s,%s)",
                (
                    "dp_privacy_test",
                    2,
                    2,
                    2,
                    0.5,
                    0.8,
                    0.4,
                    0.3,
                ),
            )
            released = cursor.fetchone()[0]
            assert released["audit_id"]
        connection.rollback()
    finally:
        connection.close()

    with psycopg.connect(ADMIN_DSN) as admin:
        with admin.cursor() as cursor:
            cursor.execute(
                "SELECT spent FROM dp_clara.ledger WHERE username='dp_clara_client'"
            )
            spent_after = float(cursor.fetchone()[0])
            assert spent_after == pytest.approx(spent_before + expected_epsilon)
            cursor.execute(
                "SELECT count(*) FROM dp_clara.audit WHERE audit_id=%s::uuid",
                (released["audit_id"],),
            )
            assert cursor.fetchone()[0] == 1


def test_budget_exhaustion_does_not_spend_or_create_audit(database):
    with psycopg.connect(ADMIN_DSN) as admin:
        with admin.cursor() as cursor:
            cursor.execute(
                "SELECT spent,(SELECT count(*) FROM dp_clara.audit "
                "WHERE username='dp_clara_client') FROM dp_clara.ledger "
                "WHERE username='dp_clara_client'"
            )
            spent_before, audits_before = cursor.fetchone()
            cursor.execute(
                "UPDATE dp_clara.ledger SET max_budget=spent "
                "WHERE username='dp_clara_client'"
            )

    try:
        with pytest.raises(psycopg.errors.InternalError_, match="budget exceeded"):
            DPClaraClient(CLIENT_DSN).fit(
                "dp_privacy_test",
                k=2,
                r=1,
                t=1,
                q=1.0,
                eps_run=0.5,
                eps_weights=0.25,
            )
    finally:
        with psycopg.connect(ADMIN_DSN) as admin:
            admin.execute(
                "UPDATE dp_clara.ledger SET max_budget=100.0 "
                "WHERE username='dp_clara_client'"
            )

    with psycopg.connect(ADMIN_DSN) as admin:
        with admin.cursor() as cursor:
            cursor.execute(
                "SELECT spent,(SELECT count(*) FROM dp_clara.audit "
                "WHERE username='dp_clara_client') FROM dp_clara.ledger "
                "WHERE username='dp_clara_client'"
            )
            spent_after, audits_after = cursor.fetchone()
    assert spent_after == pytest.approx(spent_before)
    assert audits_after == audits_before


def test_concurrent_reservations_cannot_overspend(database):
    epsilon = total_epsilon(0.5, 0.8, 0.4, 0.3, runs=2)
    with psycopg.connect(ADMIN_DSN) as admin:
        with admin.cursor() as cursor:
            cursor.execute(
                "SELECT spent,(SELECT count(*) FROM dp_clara.audit "
                "WHERE username='dp_clara_client') FROM dp_clara.ledger "
                "WHERE username='dp_clara_client'"
            )
            spent_before, audits_before = cursor.fetchone()
            cursor.execute(
                "UPDATE dp_clara.ledger SET max_budget=%s "
                "WHERE username='dp_clara_client'",
                (float(spent_before) + epsilon,),
            )

    barrier = Barrier(2)

    def run_fit():
        barrier.wait(timeout=10)
        try:
            return DPClaraClient(CLIENT_DSN).fit(
                "dp_privacy_test",
                k=2,
                r=2,
                t=2,
                q=0.5,
                eps_run=0.8,
                eps_select=0.4,
                eps_weights=0.3,
            )
        except psycopg.errors.InternalError_ as error:
            return error

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            outcomes = list(executor.map(lambda _: run_fit(), range(2)))
        with psycopg.connect(ADMIN_DSN) as admin:
            with admin.cursor() as cursor:
                cursor.execute(
                    "SELECT spent,(SELECT count(*) FROM dp_clara.audit "
                    "WHERE username='dp_clara_client') FROM dp_clara.ledger "
                    "WHERE username='dp_clara_client'"
                )
                spent_after, audits_after = cursor.fetchone()
    finally:
        with psycopg.connect(ADMIN_DSN) as admin:
            admin.execute(
                "UPDATE dp_clara.ledger SET max_budget=100.0,spent=%s "
                "WHERE username='dp_clara_client'",
                (spent_before,),
            )

    successes = [outcome for outcome in outcomes if not isinstance(outcome, psycopg.Error)]
    failures = [outcome for outcome in outcomes if isinstance(outcome, psycopg.errors.InternalError_)]
    assert len(successes) == 1
    assert len(failures) == 1
    assert "budget exceeded" in str(failures[0])
    assert spent_after == pytest.approx(spent_before + epsilon)
    assert audits_after == audits_before + 1


def test_client_cannot_read_row_counts_sizes_or_create_temp_tables(database):
    probes = [
        "SELECT n_live_tup FROM pg_catalog.pg_stat_user_tables",
        "SELECT n_tup_ins FROM pg_catalog.pg_stat_all_tables",
        "SELECT tup_inserted FROM pg_catalog.pg_stat_database",
        "SELECT reltuples FROM pg_catalog.pg_class",
        "SELECT relpages FROM pg_catalog.pg_class",
        "SELECT pg_catalog.pg_relation_size('public.dp_privacy_test'::regclass)",
        "SELECT pg_catalog.pg_total_relation_size('public.dp_privacy_test'::regclass)",
        "SELECT pg_catalog.pg_database_size(current_database())",
        "CREATE TEMP TABLE client_scratch(x int)",
    ]
    with psycopg.connect(CLIENT_DSN, autocommit=True) as client_connection:
        for probe in probes:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                client_connection.execute(probe)
        # Non-statistical catalog columns stay readable.
        client_connection.execute(
            "SELECT relname,relkind FROM pg_catalog.pg_class LIMIT 1"
        ).fetchone()


def test_fit_handles_negative_bounds_numeric_type_nulls_and_quotes(database):
    result = DPClaraClient(CLIENT_DSN).fit(
        "dp_edge_test",
        k=3,
        r=2,
        t=2,
        q=1.0,
        eps_run=1.0,
        eps_select=0.5,
        eps_weights=0.5,
    )
    centers, weights = result.to_shap()
    assert centers.shape == (3, 3)
    temperature = centers[:, 0].astype(float)
    score = centers[:, 1].astype(float)
    # is_integer rounding must stay inside non-integer bounds [-10.5, 10.5].
    assert np.all((temperature >= -10.0) & (temperature <= 10.0))
    assert np.all(temperature == np.round(temperature))
    assert np.all((score >= -3.0) & (score <= -1.0))
    assert set(centers[:, 2]).issubset({"a", "b", "it's"})
    assert np.isclose(weights.sum(), 1.0)
    assert result.epsilon_spent == pytest.approx(total_epsilon(1.0, 1.0, 0.5, 0.5, runs=2))


def test_fit_rejects_non_numeric_column_type_before_reserving(database):
    spent_before, audits_before = _client_ledger()
    with pytest.raises(psycopg.errors.InternalError_, match="numeric column must have type"):
        DPClaraClient(CLIENT_DSN).fit(
            "dp_bad_type_test", k=2, r=1, t=1, q=1.0, eps_run=0.5, eps_weights=0.25
        )
    spent_after, audits_after = _client_ledger()
    assert spent_after == pytest.approx(spent_before)
    assert audits_after == audits_before


def test_fit_leaves_no_temporary_tables_in_client_transaction(database):
    with psycopg.connect(CLIENT_DSN) as client_connection:
        client_connection.execute(
            "SELECT dp_clara.fit(%s,%s,%s,%s,%s,%s,%s,%s)",
            ("dp_privacy_test", 2, 2, 1, 0.5, 0.5, 0.25, 0.25),
        ).fetchone()
        # Still inside the client's open transaction.
        leftover = client_connection.execute(
            "SELECT count(*) FROM pg_catalog.pg_class "
            "WHERE relpersistence='t' AND relname LIKE 'dp!_clara!_%' ESCAPE '!'"
        ).fetchone()[0]
        client_connection.rollback()
    assert leftover == 0
