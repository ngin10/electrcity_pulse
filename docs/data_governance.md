# Data governance

How Pulse classifies its data, who can read what, how long each layer is kept, how tables are documented
for people and AI tools, and what would change if a source held personal data. The SQL that applies it is
[`databricks/src/setup/02_governance.sql`](../databricks/src/setup/02_governance.sql).

## Classification

Every Pulse source is published openly, and all of it describes the grid, not people: generation, demand,
prices, outages, carbon intensity and weather. **No source contains personal data.**

| Schema | Classification | Why |
|---|---|---|
| `bronze`, `silver`, `gold` | public | Open data from Elexon, NESO, Carbon Intensity, Sheffield Solar, GOV.UK, Open-Meteo |
| `ml` | internal | Pulse's own predictions and model monitoring: not secret, but not published |

These are Unity Catalog tags (`data_classification`, `contains_pii`, `layer`, `retention`), so they can be searched
and filtered, and so a policy can depend on them.

## Access tiers

| Tier | Group | bronze | silver | gold | ml | For |
|---|---|---|---|---|---|---|
| Engineer | `pulse_engineers` | all | all | all | all | Running and changing the pipelines |
| Analyst | `pulse_analysts` | none | read | read | read | Analysis, debugging a number back to its source |
| Consumer | `pulse_consumers` | none | none | read | none | Dashboards, Genie spaces, AI agents, service principals |

Least privilege: consumers only see gold, which is the documented, tested contract. Bronze holds raw API payloads
and is only for the pipeline. Grants are on schemas, so a new table inherits its tier. The ingestion side follows
the same rule: it writes to GCS with a create-only service account, and Databricks reads with a read-only one
(`databricks/src/setup/00_setup_gcp.sql`).

## Retention

| Data | Kept | Why |
|---|---|---|
| GCS landing zone and the bronze tables | Indefinitely, append-only | The raw record. Silver is rebuilt from it after a rule fix (see the [incident](incidents/2026-11-09-silver-rules-misjudged-valid-readings.md)). Some of it can't be fetched again as it was: forecasts are superseded, and sources revise history. It is small (about 1m records over three years) and public |
| Kafka topic `elexon.fuelhh` | Latest value per key (compacted) | A transport, not a store. Messages are kept at least an hour before compaction (`min.compaction.lag.ms`), so the consumer lands every revision |
| silver | Rebuildable: no extra copy | A pure function of bronze and the rules |
| `silver.rejected` | Until the next full refresh of silver | Rebuilt from bronze with the current rules |
| gold | Rebuildable from silver | Materialized views |
| `gold.feature_store_day_ahead` and the `ml` tables | 365 days of Delta time travel | Reproduce any prediction: the features served, the model version and the explanation |
| `gold.source_freshness` | Indefinitely, append-only | One row per source per day: the freshness record |

## Documentation and lineage, for people and for AI

- **Tables** say their grain (what one row is) in their comment, for example "one row per settlement date,
  period and fuel type; the latest revision".
- **Gold columns** each have a description with the unit, the time zone and the catch. Examples: interconnectors
  are flows, not generation; sum MWh, not MW; use `is_complete` before trusting a day. They live in
  [`catalog_docs.py`](../databricks/src/pulse/catalog_docs.py) and are written as Unity Catalog column comments.
  CI fails if a gold column has no description, and the daily health task reports any column whose comment is
  missing in the catalog.
- **Features** have a catalogue (`ml.feature_catalogue`) with each feature's definition, source and leakage rule.
- **Lineage** is recorded by Unity Catalog for every pipeline update, job and query, at table and column level.
  Each silver row also keeps its own lineage: the source file or Kafka offset it came from.
- **Usage**: `02_governance.sql` reports reads per gold table over 30 days (from `system.access.table_lineage`),
  so unused tables can be retired and heavily used ones get the strictest checks.

These comments are what Genie, AI/BI and coding assistants read when they write SQL. A column called
`renewable_share` with no description is easy to misuse. With one, the definition travels with the data.

## If a source with personal data were added

None is planned, but these are the rules it would have to meet (UK GDPR):

- **Minimisation**: land only the fields the purpose needs, and drop the rest before bronze, because bronze
  is kept indefinitely.
- **Purpose limitation**: record the purpose in the table comment and a `purpose` tag. A new use needs a review,
  not just a grant.
- **Masking**: Unity Catalog column masks for identifiers (only an authorised group sees raw values) and row
  filters where access depends on the row. Tag the columns `contains_pii = true`. No consumer-tier access unless
  masked or aggregated.
- **Retention and erasure**: a finite retention period, enforced by a scheduled delete, then `VACUUM` so deleted
  data is physically removed. Because bronze is append-only and kept forever, personal data would need its own
  bronze table with a retention period, or would have to be pseudonymised before landing.
