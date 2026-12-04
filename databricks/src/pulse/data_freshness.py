"""Freshness SLAs for the silver tables: how old each source's newest data may be when the daily job finishes.

The bronze check in the health notebook asks "are files still landing?". This asks the question a user cares
about: "is the data itself recent?". A source can keep landing files that hold nothing new, for example an API
that keeps answering with yesterday's figures.

Each SLA measures the data's own time (when a period started, when a forecast or notice was published), never
the time Pulse fetched it, except where noted. Limits follow each source's publishing rhythm, measured at the
end of the 07:00 UK daily job. The health notebook checks them, fails the job on a breach (which emails the
owner, see resources/job.yml) and appends every result to gold.source_freshness, so freshness can be reported
over time, not only checked today. Plain Python: no Spark, so it is unit-tested in tests/.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class FreshnessSLA:
    table: str              # the silver table
    timestamp_sql: str      # SQL for the time of each row (UTC); the newest one is compared with now
    max_age_hours: float    # breach when the newest row is older than this
    why: str                # the reasoning behind the limit, shown with the result
    where_sql: str = 'TRUE'  # only rows that count, e.g. actuals rather than forecasts


DAY = 24
# End of a UK settlement day, for sources that only give a date
_END_OF_DAY = "to_utc_timestamp(CAST(date_add(settlement_date, 1) AS TIMESTAMP), 'Europe/London')"

FRESHNESS = (
    FreshnessSLA('fuelhh', 'start_time', DAY, 'Elexon publishes every half hour; the Kafka producer polls every 30 minutes'),
    FreshnessSLA('demand_outturn', 'start_time', DAY, 'Elexon publishes each half hour shortly after it ends'),
    FreshnessSLA('wind_solar_actual', 'start_time', DAY, 'Elexon publishes AGWS within hours'),
    FreshnessSLA('system_prices', 'start_time', DAY, 'Elexon publishes system prices within the hour'),
    FreshnessSLA('market_index', 'start_time', DAY, 'Elexon publishes MID within the hour'),
    FreshnessSLA('wind_forecast', 'publish_time', DAY, 'WINDFOR is republished several times a day'),
    FreshnessSLA('demand_forecast', 'publish_time', DAY, 'NDF is published every day; the model needs the 17:00-18:00 one'),
    FreshnessSLA('wind_solar_forecast', 'publish_time', DAY, 'DGWS day-ahead is published every day around 16:45'),
    FreshnessSLA('remit_outages', 'publish_time', 2 * DAY, 'REMIT notices arrive many times a day, but a quiet day is possible'),
    FreshnessSLA('carbon_intensity', 'period_start', DAY, 'The API estimates each half hour after it ends',
                 where_sql='actual_gco2_kwh IS NOT NULL'),
    FreshnessSLA('pv_live', 'datetime_gmt', DAY, 'PV_Live estimates each half hour shortly after it ends'),
    FreshnessSLA('neso_demand', _END_OF_DAY, 28 * DAY, 'NESO publishes historic demand about three weeks behind'),
    # The rows' own times are forecast target hours, partly in the future, so measure the fetch instead
    FreshnessSLA('weather_day_ahead', 'fetched_at', DAY, 'Fetched daily for tomorrow; the time measured is the fetch'),
    FreshnessSLA('weather_historical', 'time', 2 * DAY, 'Open-Meteo stitched forecasts reach up to about the present'),
)
# Not checked: bank_holidays (GOV.UK publishes a year or more ahead, so "fresh" has no meaning there)


def grade(age_hours, sla):
    """'no_data' when the table has no rows that count, 'stale' past the limit, otherwise 'ok'."""
    if age_hours is None:
        return 'no_data'
    return 'stale' if age_hours > sla.max_age_hours else 'ok'


def describe_breach(sla, newest, age_hours):
    if newest is None:
        return f'silver.{sla.table}: no rows to measure freshness on'
    return (f'silver.{sla.table}: newest data {newest:%Y-%m-%d %H:%M} UTC is {age_hours:.1f}h old '
            f'(limit {sla.max_age_hours:g}h: {sla.why})')
