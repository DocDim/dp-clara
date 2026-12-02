-- One-off migration for volumes created before the registry stored
-- table_schema/table_name and dropped row_count. Not run at init.
ALTER TABLE dp_clara.datasets
    ADD COLUMN IF NOT EXISTS table_schema text;
ALTER TABLE dp_clara.datasets
    ADD COLUMN IF NOT EXISTS table_name text;

UPDATE dp_clara.datasets d
SET table_schema=n.nspname, table_name=c.relname
FROM pg_catalog.pg_class c
JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
WHERE d.table_oid=c.oid
  AND (d.table_schema IS NULL OR d.table_name IS NULL);

DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM dp_clara.datasets
        WHERE table_schema IS NULL OR table_name IS NULL
    ) THEN
        RAISE EXCEPTION 'cannot migrate stale dataset registrations; resolve missing relations first';
    END IF;
END $$;

ALTER TABLE dp_clara.datasets
    ALTER COLUMN table_schema SET NOT NULL;
ALTER TABLE dp_clara.datasets
    ALTER COLUMN table_name SET NOT NULL;
ALTER TABLE dp_clara.datasets
    DROP COLUMN IF EXISTS row_count;
