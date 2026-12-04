"""Every gold column is documented, and the description reaches the column's metadata (its Unity Catalog comment)."""
import pytest
from pyspark.sql import functions as F

from pulse import gold
from pulse.catalog_docs import TABLES, describe, undocumented, with_comments
from pulse.sources import SOURCES

SILVER = {source.table: source for source in SOURCES}


def empty_silver(spark, table):
    """An empty frame with the silver table's columns and types, built in the JVM (no Python worker)."""
    fields = SILVER[table].fields
    return spark.range(0).select(*[F.lit(None).cast(f.type).alias(name) for name, f in fields.items()])


@pytest.fixture(scope='module')
def gold_tables(spark):
    s = lambda table: empty_silver(spark, table)
    dates = gold.dim_date(s('fuelhh'), s('bank_holidays'))
    grid = gold.grid_half_hourly(s('fuelhh'), s('demand_outturn'), s('neso_demand'), s('system_prices'),
                                 s('market_index'), s('carbon_intensity'), s('pv_live'))
    daily = gold.generation_daily(grid)
    weather = gold.weather_daily(s('weather_day_ahead'), s('weather_historical'))
    outages = gold.outages_day_ahead(s('remit_outages'), dates)
    features = gold.features_day_ahead(dates, daily, grid, s('wind_solar_forecast'), s('wind_forecast'),
                                       s('demand_forecast'), weather, outages)
    return {'dim_date': dates, 'grid_half_hourly': grid, 'generation_daily': daily, 'weather_daily': weather,
            'outages_day_ahead': outages, 'features_day_ahead': features}


def test_every_gold_table_has_an_entry(gold_tables):
    assert set(gold_tables) == set(TABLES)


@pytest.mark.parametrize('table', sorted(TABLES))
def test_every_gold_column_is_documented(gold_tables, table):
    # A new gold column needs a description in pulse/catalog_docs.py before it can merge
    assert undocumented(table, gold_tables[table].columns) == []


@pytest.mark.parametrize('table', sorted(TABLES))
def test_comments_are_attached_as_column_metadata(gold_tables, table):
    described = with_comments(gold_tables[table], table)
    assert described.columns == gold_tables[table].columns
    for field in described.schema.fields:
        assert field.metadata.get('comment') == describe(table, field.name)


def test_generated_columns_are_described_by_pattern():
    assert 'FUELHH code CCGT' in describe('grid_half_hourly', 'fuel_ccgt_mw')
    assert 'positive = import' in describe('grid_half_hourly', 'fuel_intnsl_mw')
    assert 'dogger_bank' in describe('features_day_ahead', 'dogger_bank_wx_wind_100m_kmh')
    assert describe('grid_half_hourly', 'fuel_madeup_mw') is None
