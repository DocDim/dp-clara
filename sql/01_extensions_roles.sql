CREATE EXTENSION IF NOT EXISTS plpython3u;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='dp_clara_owner') THEN
        CREATE ROLE dp_clara_owner NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='dp_clara_admin') THEN
        CREATE ROLE dp_clara_admin NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='dp_clara_client') THEN
        CREATE ROLE dp_clara_client LOGIN PASSWORD 'dp_clara_client';
    ELSE
        ALTER ROLE dp_clara_client LOGIN PASSWORD 'dp_clara_client';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='dp_clara_reserver') THEN
        CREATE ROLE dp_clara_reserver LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION;
    ELSE
        ALTER ROLE dp_clara_reserver LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION;
    END IF;
END $$;

GRANT dp_clara_admin TO postgres, dp_clara_owner;
