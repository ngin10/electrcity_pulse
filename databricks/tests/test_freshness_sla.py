"""Every freshness SLA points at a real silver table, and its SQL resolves against that table's columns."""
import pytest
from pyspark.sql import functions as F

from pulse.data_freshness import FRESHNESS
from pulse.sources import SOURCES

SILVER = {source.table: source for source in SOURCES}


@pytest.mark.parametrize('sla', FRESHNESS, ids=lambda sla: sla.table)
def test_sla_sql_resolves_on_the_silver_schema(spark, sla):
    assert sla.table in SILVER
    fields = SILVER[sla.table].fields
    empty = spark.range(0).select(*[F.lit(None).cast(f.type).alias(name) for name, f in fields.items()])
    # Analysis fails here if a column is misspelt or the expression isn't a timestamp
    newest = empty.where(sla.where_sql).agg(F.max(F.expr(sla.timestamp_sql)).alias('newest'))
    assert newest.schema['newest'].dataType.typeName() == 'timestamp'


def test_every_time_series_source_has_an_sla():
    # bank_holidays is published a year ahead, so it is the one source without a freshness limit
    assert set(SILVER) - {sla.table for sla in FRESHNESS} == {'bank_holidays'}
