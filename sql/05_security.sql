ALTER SCHEMA dp_clara OWNER TO dp_clara_owner;
ALTER TABLE dp_clara.datasets OWNER TO dp_clara_owner;
ALTER TABLE dp_clara.ledger OWNER TO dp_clara_owner;
ALTER TABLE dp_clara.audit OWNER TO dp_clara_owner;
ALTER FUNCTION dp_clara.fit(text,integer,integer,integer,double precision,double precision,double precision,double precision) OWNER TO dp_clara_owner;
ALTER FUNCTION dp_clara.set_budget(name,double precision) OWNER TO dp_clara_owner;
ALTER FUNCTION dp_clara.register_dataset(text,text,text,jsonb) OWNER TO dp_clara_owner;

REVOKE ALL ON SCHEMA dp_clara FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA dp_clara FROM PUBLIC;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA dp_clara FROM PUBLIC;
GRANT USAGE ON SCHEMA dp_clara TO dp_clara_client;
GRANT EXECUTE ON FUNCTION dp_clara.fit(text,integer,integer,integer,double precision,double precision,double precision,double precision) TO dp_clara_client;

-- Catalog hardening. By default every role can read exact live-row counts,
-- insert/delete counters, and relation sizes for every table. Those are
-- non-private releases of dataset size and of single-row changes, so they
-- are restricted to pg_read_all_stats (and superusers).

-- pg_class: keep every column readable except the size estimates.
DO $$
DECLARE
    visible_columns text;
BEGIN
    SELECT string_agg(pg_catalog.quote_ident(attname), ',' ORDER BY attnum)
    INTO visible_columns
    FROM pg_catalog.pg_attribute
    WHERE attrelid='pg_catalog.pg_class'::regclass
      AND attnum>0
      AND NOT attisdropped
      AND attname NOT IN ('relpages','reltuples','relallvisible','relallfrozen');
    REVOKE SELECT ON pg_catalog.pg_class FROM PUBLIC;
    EXECUTE format('GRANT SELECT (%s) ON pg_catalog.pg_class TO PUBLIC', visible_columns);
    GRANT SELECT ON pg_catalog.pg_class TO pg_read_all_stats;
END $$;

-- Statistics and size functions back pg_stat_*/pg_statio_* views and the
-- pg_*_size helpers.
DO $$
DECLARE
    f regprocedure;
BEGIN
    FOR f IN
        SELECT p.oid::regprocedure
        FROM pg_catalog.pg_proc p
        WHERE p.pronamespace='pg_catalog'::regnamespace
          AND (p.proname LIKE 'pg\_stat\_get\_%'
               OR p.proname IN ('pg_relation_size','pg_table_size','pg_indexes_size',
                                'pg_total_relation_size','pg_database_size',
                                'pg_tablespace_size'))
    LOOP
        EXECUTE format('REVOKE EXECUTE ON FUNCTION %s FROM PUBLIC', f);
        EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO pg_read_all_stats', f);
    END LOOP;
END $$;

-- Only the fit owner creates temporary tables; clients cannot pre-create or
-- shadow objects in their session's temporary schema.
DO $$
BEGIN
    EXECUTE format('REVOKE TEMPORARY ON DATABASE %I FROM PUBLIC', current_database());
    EXECUTE format('GRANT TEMPORARY ON DATABASE %I TO dp_clara_owner', current_database());
END $$;
