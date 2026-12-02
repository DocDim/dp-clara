CREATE OR REPLACE FUNCTION dp_clara.set_budget(p_username name, p_max_budget double precision)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
BEGIN
    IF NOT pg_catalog.pg_has_role(session_user,'dp_clara_admin','MEMBER') THEN
        RAISE EXCEPTION 'only an administrator may set budgets';
    END IF;
    INSERT INTO dp_clara.ledger(username,max_budget,spent)
    VALUES(p_username,p_max_budget,0)
    ON CONFLICT(username) DO UPDATE
    SET max_budget=EXCLUDED.max_budget, updated_at=clock_timestamp();
END $$;

CREATE OR REPLACE FUNCTION dp_clara.register_dataset(
    p_name text,
    p_schema text,
    p_table text,
    p_schema_json jsonb
) RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE v_oid oid;
BEGIN
    IF NOT pg_catalog.pg_has_role(session_user,'dp_clara_admin','MEMBER') THEN
        RAISE EXCEPTION 'only an administrator may register datasets';
    END IF;
    IF p_name IS NULL OR length(btrim(p_name))=0 THEN
        RAISE EXCEPTION 'dataset name must be non-empty';
    END IF;
    IF p_schema_json IS NULL OR jsonb_typeof(p_schema_json)<>'object' THEN
        RAISE EXCEPTION 'public schema must be a JSON object';
    END IF;
    IF p_schema IS NULL
       OR p_schema IN ('pg_catalog','information_schema','dp_clara')
       OR left(p_schema,8)='pg_temp_' THEN
        RAISE EXCEPTION 'system and temporary schemas cannot be registered';
    END IF;

    SELECT c.oid INTO v_oid
    FROM pg_catalog.pg_class c
    JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
    WHERE n.nspname=p_schema AND c.relname=p_table
      AND c.relkind='r'
      AND c.relowner='dp_clara_owner'::regrole;
    IF v_oid IS NULL THEN
        RAISE EXCEPTION 'unknown or unapproved table';
    END IF;
    INSERT INTO dp_clara.datasets(
        name,table_oid,table_schema,table_name,schema_json
    )
    VALUES(p_name,v_oid,p_schema,p_table,p_schema_json)
    ON CONFLICT(name) DO UPDATE
    SET table_oid=EXCLUDED.table_oid,
        table_schema=EXCLUDED.table_schema,
        table_name=EXCLUDED.table_name,
        schema_json=EXCLUDED.schema_json,
        registered_at=clock_timestamp();
END $$;
