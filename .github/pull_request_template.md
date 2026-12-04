## What and why

## How it was tested
- [ ] `pytest tests` and `pytest databricks/tests` pass (CI runs both, plus lint and security)
- [ ] New behaviour has a test; a bug fix has a test that failed before the fix

## Data impact
- [ ] Silver rule changed? A regression test shows the case on a real response
- [ ] Gold column added or changed? Its description in `databricks/src/pulse/catalog_docs.py` is updated
- [ ] Envelope or landing schema changed? `schema_version` and the silver contract are updated
- [ ] Needs a full refresh or a backfill? Steps:
