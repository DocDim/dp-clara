CREATE SCHEMA IF NOT EXISTS dp_clara;

CREATE TABLE IF NOT EXISTS dp_clara.datasets (
    name text PRIMARY KEY,
    table_oid oid NOT NULL,
    table_schema text NOT NULL,
    table_name text NOT NULL,
    schema_json jsonb NOT NULL,
    registered_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS dp_clara.ledger (
    username name NOT NULL PRIMARY KEY,
    max_budget double precision NOT NULL CHECK (max_budget >= 0),
    spent double precision NOT NULL DEFAULT 0 CHECK (spent >= 0),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS dp_clara.audit (
    audit_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    username name NOT NULL,
    table_oid oid NOT NULL,
    k integer NOT NULL,
    r integer NOT NULL,
    epsilon_total double precision NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

ALTER TABLE dp_clara.datasets OWNER TO dp_clara_owner;
ALTER TABLE dp_clara.ledger OWNER TO dp_clara_owner;
ALTER TABLE dp_clara.audit OWNER TO dp_clara_owner;
GRANT USAGE ON SCHEMA dp_clara TO dp_clara_reserver;
GRANT SELECT (username,max_budget,spent), UPDATE (spent,updated_at)
    ON dp_clara.ledger TO dp_clara_reserver;
GRANT INSERT (username,table_oid,k,r,epsilon_total), SELECT (audit_id)
    ON dp_clara.audit TO dp_clara_reserver;
REVOKE ALL ON SCHEMA dp_clara FROM PUBLIC;
