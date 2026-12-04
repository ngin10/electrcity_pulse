-- Databricks notebook source
-- MAGIC %md
-- MAGIC # Governance: classification, access tiers, and usage and lineage reports
-- MAGIC
-- MAGIC Run once after the first deploy, and again when a schema is added. The policy behind it is
-- MAGIC [docs/data_governance.md](../../../docs/data_governance.md).
-- MAGIC
-- MAGIC **Before running**, create three account groups (Settings > Identity and access > Groups):
-- MAGIC `pulse_engineers`, `pulse_analysts`, `pulse_consumers`. On Free Edition, where you are the only user,
-- MAGIC the grants still run and document the intended tiers.
-- MAGIC
-- MAGIC Uses the `pulse` catalog; on Free Edition with the built-in catalog, replace `pulse` with `workspace`.

-- COMMAND ----------

-- MAGIC %md ## Classification
-- MAGIC Pulse holds no personal data: every source is published openly and is about the grid, not about people.
-- MAGIC The tags make that explicit and searchable, and are the hook for stricter rules if a personal-data source
-- MAGIC is ever added.

-- COMMAND ----------

ALTER CATALOG pulse SET TAGS ('data_classification' = 'public', 'contains_pii' = 'false', 'owner_team' = 'pulse_engineers');

ALTER SCHEMA pulse.bronze SET TAGS ('layer' = 'bronze', 'data_classification' = 'public', 'contains_pii' = 'false',
                                    'retention' = 'indefinite: raw record, the only copy of forecasts as published');
ALTER SCHEMA pulse.silver SET TAGS ('layer' = 'silver', 'data_classification' = 'public', 'contains_pii' = 'false',
                                    'retention' = 'rebuildable from bronze');
ALTER SCHEMA pulse.gold   SET TAGS ('layer' = 'gold', 'data_classification' = 'public', 'contains_pii' = 'false',
                                    'retention' = 'rebuildable from silver', 'certified' = 'true');
ALTER SCHEMA pulse.ml     SET TAGS ('layer' = 'ml', 'data_classification' = 'internal', 'contains_pii' = 'false',
                                    'retention' = 'append-only audit trail of predictions, 365 days of time travel');

-- COMMAND ----------

-- MAGIC %md ## Access tiers
-- MAGIC
-- MAGIC | Tier | Group | bronze | silver | gold | ml |
-- MAGIC |---|---|---|---|---|---|
-- MAGIC | Engineer | `pulse_engineers` | all | all | all | all |
-- MAGIC | Analyst | `pulse_analysts` | none | read | read | read |
-- MAGIC | Consumer | `pulse_consumers` | none | none | read | none |
-- MAGIC
-- MAGIC Consumers (dashboards, Genie spaces, agents, service principals) see only gold: the documented, tested
-- MAGIC contract. Bronze holds raw payloads and is for the pipeline and its engineers. The pipelines and jobs run as
-- MAGIC their owner (an engineer) and need nothing else.

-- COMMAND ----------

GRANT USE CATALOG ON CATALOG pulse TO pulse_engineers;
GRANT USE CATALOG ON CATALOG pulse TO pulse_analysts;
GRANT USE CATALOG ON CATALOG pulse TO pulse_consumers;

GRANT ALL PRIVILEGES ON SCHEMA pulse.bronze TO pulse_engineers;
GRANT ALL PRIVILEGES ON SCHEMA pulse.silver TO pulse_engineers;
GRANT ALL PRIVILEGES ON SCHEMA pulse.gold   TO pulse_engineers;
GRANT ALL PRIVILEGES ON SCHEMA pulse.ml     TO pulse_engineers;

-- Schema-level SELECT covers every table and view in the schema, including ones created later
GRANT USE SCHEMA, SELECT ON SCHEMA pulse.silver TO pulse_analysts;
GRANT USE SCHEMA, SELECT ON SCHEMA pulse.gold   TO pulse_analysts;
GRANT USE SCHEMA, SELECT ON SCHEMA pulse.ml     TO pulse_analysts;

GRANT USE SCHEMA, SELECT ON SCHEMA pulse.gold   TO pulse_consumers;

-- COMMAND ----------

-- Check: who can do what
SHOW GRANTS ON SCHEMA pulse.gold;

-- COMMAND ----------

-- MAGIC %md ## Is the documentation complete?
-- MAGIC Gold column comments come from `databricks/src/pulse/catalog_docs.py` (CI fails on a gold column without one).

-- COMMAND ----------

SELECT table_name,
       count(*)                                          AS columns,
       count_if(comment IS NULL OR trim(comment) = '')   AS without_comment
FROM pulse.information_schema.columns
WHERE table_schema = 'gold'
GROUP BY table_name
ORDER BY without_comment DESC, table_name;

-- COMMAND ----------

-- MAGIC %md ## Lineage
-- MAGIC Unity Catalog records table and column lineage for every pipeline update, job and query on Unity Catalog
-- MAGIC compute: nothing to turn on. See it per table in Catalog Explorer > Lineage, or query the system tables
-- MAGIC (needs the `system.access` schema enabled by an account admin).

-- COMMAND ----------

-- Where each gold table's data comes from, one hop up
SELECT DISTINCT target_table_full_name, source_table_full_name
FROM system.access.table_lineage
WHERE target_table_catalog = 'pulse' AND target_table_schema = 'gold' AND source_table_full_name IS NOT NULL
ORDER BY target_table_full_name, source_table_full_name;

-- COMMAND ----------

-- Which silver columns feed the model's target
SELECT DISTINCT source_table_full_name, source_column_name, target_column_name
FROM system.access.column_lineage
WHERE target_table_full_name = 'pulse.gold.generation_daily' AND target_column_name = 'renewable_share';

-- COMMAND ----------

-- MAGIC %md ## Is the data used?
-- MAGIC Reads of each gold table over the last 30 days, and by how many people or services. A table no one reads
-- MAGIC is a candidate to retire; a table many read deserves the strictest checks.

-- COMMAND ----------

SELECT source_table_full_name                        AS gold_table,
       count(*)                                      AS reads_30d,
       count(DISTINCT created_by)                    AS distinct_readers,
       count_if(entity_type IN ('JOB', 'PIPELINE'))  AS reads_by_jobs_and_pipelines,
       count_if(entity_type NOT IN ('JOB', 'PIPELINE')) AS reads_by_people_and_tools,
       max(event_time)                               AS last_read_at
FROM system.access.table_lineage
WHERE source_table_catalog = 'pulse' AND source_table_schema = 'gold'
  AND event_date >= current_date() - INTERVAL 30 DAYS
GROUP BY source_table_full_name
ORDER BY reads_30d DESC;

-- COMMAND ----------

-- MAGIC %md ## Freshness over time
-- MAGIC Filled daily by the health task: the share of days each source met its SLA.

-- COMMAND ----------

SELECT source_table,
       count(*)                                    AS days_checked,
       round(avg(CAST(status = 'ok' AS INT)), 3)   AS sla_attainment,
       max(age_hours)                              AS worst_age_hours,
       max_by(status, checked_at)                  AS latest_status
FROM pulse.gold.source_freshness
WHERE checked_at >= current_date() - INTERVAL 90 DAYS
GROUP BY source_table
ORDER BY sla_attainment, source_table;
