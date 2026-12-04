"""Column descriptions for every gold table, written into Unity Catalog as column comments.

Gold is what people, dashboards and AI agents (Genie, assistants writing SQL) read, so each column says what it
is, its unit, its time zone and its catch (interconnectors are flows; sum MWh, not MW; use is_complete). The
pipeline attaches these to the DataFrame as column metadata (`with_comments`), and Unity Catalog stores them as
the columns' comments. databricks/tests/test_catalog_docs.py fails CI if a gold column has no description.

Descriptions are looked up in order: the table's own entry, then COMMON (columns that mean the same thing in
every table), then the patterns for generated columns (one per fuel type, one per weather point).
"""
import re

from pyspark.sql import functions as F

from pulse.settings import FORECAST_CUTOFF_HOUR_UTC, FUEL_CATEGORIES, KNOWN_FUEL_TYPES, WEATHER_POINTS

FUEL_NAMES = {
    'BIOMASS': 'biomass', 'CCGT': 'combined-cycle gas turbines', 'COAL': 'coal', 'NPSHYD': 'hydro (not pumped storage)',
    'NUCLEAR': 'nuclear', 'OCGT': 'open-cycle gas turbines', 'OIL': 'oil', 'OTHER': 'other fuels', 'WIND': 'metered wind',
    'PS': 'pumped storage (negative while pumping)',
    'INTELEC': 'the ElecLink interconnector (France)', 'INTEW': 'the East-West interconnector (Ireland)',
    'INTFR': 'the IFA interconnector (France)', 'INTGRNL': 'the Greenlink interconnector (Ireland)',
    'INTIFA2': 'the IFA2 interconnector (France)', 'INTIRL': 'the Moyle interconnector (Northern Ireland)',
    'INTNED': 'the BritNed interconnector (Netherlands)', 'INTNEM': 'the Nemo Link interconnector (Belgium)',
    'INTNSL': 'the North Sea Link interconnector (Norway)', 'INTVKL': 'the Viking Link interconnector (Denmark)',
}

_CATEGORY_FUELS = {category: ', '.join(fuels) for category, fuels in FUEL_CATEGORIES.items()}
_CUTOFF = f'{FORECAST_CUTOFF_HOUR_UTC}:00 UTC on the day before target_date'

COMMON = {
    'settlement_date': 'Settlement day: a UK local calendar day (Europe/London), not a UTC date.',
    'settlement_period': 'Half-hour within the settlement day, from 1. A day has 48, or 46/50 on clock-change days.',
    'start_time': 'Start of the half-hour settlement period, UTC. Use this for exact time-series joins.',
    'target_date': 'The UK day being forecast. One row per target date.',
    'cutoff': f'When the day-ahead forecast for target_date is made: {_CUTOFF}. Every feature was known by then.',
    'renewable_share': ('Renewable (wind, hydro, biomass) / domestic generation, 0-1. Excludes interconnectors, '
                        'and embedded wind and solar, which FUELHH cannot see.'),
    'low_carbon_share': 'Renewable plus nuclear / domestic generation, 0-1.',
    'renewable_share_incl_embedded': ('Renewable share counting NESO-estimated embedded wind and solar in both '
                                      'numerator and denominator, 0-1. NULL when the NESO estimates are missing.'),
    'day_of_week': 'ISO day of week: 1 = Monday ... 7 = Sunday.',
    'is_weekend': 'True on Saturday and Sunday.',
    'month': 'Calendar month, 1-12.',
    'day_of_year': 'Day of the year, 1-366.',
    'periods_in_day': 'Settlement periods in the day: 48, or 46 on the spring and 50 on the autumn clock change.',
    'is_clock_change': 'True on the two days a year when UK clocks change (periods_in_day is not 48).',
    'is_bank_holiday_england_wales': 'True on a GOV.UK bank holiday in England and Wales.',
}

TABLES = {
    'dim_date': {
        'date': 'UK calendar date. Primary key. Covers every FUELHH date plus two days ahead.',
        'year': 'Calendar year.',
        'day_of_month': 'Day of the month, 1-31.',
        'week_of_year': 'ISO week number, 1-53.',
        'is_bank_holiday_scotland': 'True on a GOV.UK bank holiday in Scotland.',
        'is_bank_holiday_northern_ireland': 'True on a GOV.UK bank holiday in Northern Ireland.',
        'bank_holiday_name': 'Name of the England and Wales bank holiday, NULL on other days.',
    },
    'grid_half_hourly': {
        'domestic_generation_mw': 'GB generation, MW averaged over the half hour: every FUELHH fuel type except interconnectors.',
        'net_imports_mw': 'Net interconnector flow, MW: positive = GB importing, negative = exporting. Not generation.',
        **{f'{category}_mw': f'{category.capitalize()} generation, MW ({fuels}).' for category, fuels in _CATEGORY_FUELS.items()},
        'unlisted_fuels_mw': 'Generation from fuel types gold does not know yet, MW. Counted in domestic_generation_mw. Should be 0.',
        'fuel_types_reported': 'Fuel types FUELHH reported for the period. A drop means a partial publication.',
        'initial_demand_outturn_mw': 'Elexon initial national demand outturn (INDO), MW.',
        'initial_transmission_demand_outturn_mw': 'Elexon initial transmission system demand outturn (ITSDO), MW.',
        'neso_national_demand_mw': 'NESO national demand (ND), MW. Published about three weeks late.',
        'neso_transmission_demand_mw': 'NESO transmission system demand (TSD), MW.',
        'embedded_wind_generation_mw': 'NESO estimate of wind generation embedded in distribution networks, MW. Invisible to FUELHH.',
        'embedded_solar_generation_mw': 'NESO estimate of embedded solar generation, MW. Invisible to FUELHH.',
        'embedded_wind_capacity_mw': 'NESO estimate of embedded wind capacity, MW.',
        'embedded_solar_capacity_mw': 'NESO estimate of embedded solar capacity, MW.',
        'system_price_gbp_mwh': 'Elexon system (imbalance) price, GBP per MWh (the system sell price; buy and sell are equal since 2015).',
        'net_imbalance_volume_mwh': 'Net imbalance volume, MWh: positive = system short.',
        'market_index_price_gbp_mwh': 'APX market index price, GBP per MWh.',
        'market_index_volume_mwh': 'APX market index traded volume, MWh.',
        'carbon_intensity_forecast_gco2_kwh': 'Carbon Intensity API forecast, gCO2 per kWh.',
        'carbon_intensity_actual_gco2_kwh': 'Carbon Intensity API estimated actual, gCO2 per kWh.',
        'pv_live_solar_mw': 'Sheffield Solar PV_Live national solar estimate, MW (re-stamped to the period start).',
    },
    'generation_daily': {
        'settlement_date': 'Settlement day (UK local). Primary key.',
        'periods_present': 'Half-hours with FUELHH data. Compare with periods_expected.',
        'periods_expected': 'Half-hours the day should have: 48, or 46/50 on clock-change days.',
        'is_complete': 'True when every period is present. Do not trust daily totals or shares when false.',
        'periods_with_embedded': 'Half-hours with a NESO embedded solar estimate.',
        'domestic_generation_mwh': 'GB generation over the day, MWh (sum of MW x 0.5). Excludes interconnectors.',
        'net_imports_mwh': 'Net interconnector energy over the day, MWh: positive = imported.',
        **{f'{category}_mwh': f'{category.capitalize()} energy over the day, MWh ({fuels}).' for category, fuels in _CATEGORY_FUELS.items()},
        'embedded_wind_generation_mwh': 'NESO-estimated embedded wind energy over the day, MWh.',
        'embedded_solar_generation_mwh': 'NESO-estimated embedded solar energy over the day, MWh.',
        'renewable_share': ('The model target: renewable_mwh / domestic_generation_mwh, 0-1. Energy-weighted, not '
                            'the mean of half-hourly shares.'),
        'low_carbon_share': '(renewable_mwh + nuclear_mwh) / domestic_generation_mwh, 0-1.',
        'renewable_share_incl_embedded': 'Renewable share including embedded wind and solar, 0-1. NULL unless every period has NESO estimates.',
    },
    'weather_daily': {
        'date': 'UK calendar date the hours fall in.',
        'location': f'Weather point: one of {", ".join(name for name, _, _ in WEATHER_POINTS)}.',
        'kind': 'day_ahead = forecast made about a day earlier (safe as model input); historical = near-actual weather.',
        'hours_present': 'Hourly values in the day: 24, or 23/25 on clock-change days.',
        'wind_speed_100m_mean_kmh': 'Mean wind speed at 100 m (turbine hub height), km/h.',
        'wind_speed_100m_max_kmh': 'Maximum hourly wind speed at 100 m, km/h.',
        'wind_speed_10m_mean_kmh': 'Mean wind speed at 10 m, km/h.',
        'shortwave_radiation_mean_wm2': 'Mean shortwave solar radiation, W/m2.',
        'temperature_mean_c': 'Mean air temperature at 2 m, degrees C.',
        'temperature_min_c': 'Minimum air temperature at 2 m, degrees C.',
        'temperature_max_c': 'Maximum air temperature at 2 m, degrees C.',
        'cloud_cover_mean_pct': 'Mean cloud cover, percent.',
    },
    'outages_day_ahead': {
        'target_date': 'The UK day. Primary key.',
        'unavailable_gas_mw': f'Gas capacity unavailable that day per REMIT notices known at {_CUTOFF}, MW. NULL before REMIT history starts.',
        'unavailable_nuclear_mw': f'Nuclear capacity unavailable per REMIT notices known at {_CUTOFF}, MW.',
        'unavailable_wind_mw': f'Wind capacity unavailable per REMIT notices known at {_CUTOFF}, MW.',
        'unavailable_other_mw': f'Other capacity unavailable per REMIT notices known at {_CUTOFF}, MW.',
        'active_outage_notices': 'Distinct active REMIT outage messages overlapping the day, as known at the cutoff.',
    },
    'features_day_ahead': {
        'fc_solar_mean_mw': 'Elexon day-ahead solar forecast for target_date, mean MW, latest published before the cutoff.',
        'fc_wind_offshore_mean_mw': 'Elexon day-ahead offshore wind forecast, mean MW, latest before the cutoff.',
        'fc_wind_onshore_mean_mw': 'Elexon day-ahead onshore wind forecast, mean MW, latest before the cutoff.',
        'fc_wind_solar_mean_mw': 'Sum of the three day-ahead wind and solar forecasts, mean MW. Required for is_trainable.',
        'fc_wind_solar_periods': 'Settlement periods the day-ahead wind and solar forecast covers.',
        'windfor_wind_mean_mw': 'Elexon WINDFOR wind forecast for target_date, mean MW, latest before the cutoff.',
        'windfor_wind_max_mw': 'Elexon WINDFOR wind forecast, maximum MW.',
        'fc_demand_mean_mw': 'Elexon national demand forecast for target_date, mean MW, latest before the cutoff. Required for is_trainable.',
        'fc_demand_peak_mw': 'Elexon national demand forecast, peak MW.',
        'fc_demand_periods': 'Settlement periods the demand forecast covers.',
        'fc_wind_solar_share_of_demand': 'fc_wind_solar_mean_mw / fc_demand_mean_mw: how much of forecast demand forecast wind and solar could cover.',
        'wx_wind_100m_mean_kmh': 'Day-ahead forecast wind speed at 100 m, mean over the 5 points, km/h. Required for is_trainable.',
        'wx_temperature_mean_c': 'Day-ahead forecast temperature, mean over the 5 points, degrees C.',
        'wx_cloud_cover_mean_pct': 'Day-ahead forecast cloud cover, mean over the 5 points, percent.',
        'wx_radiation_mean_wm2': 'Day-ahead forecast solar radiation, mean over the 5 points, W/m2.',
        'unavailable_gas_mw': 'Gas capacity out per REMIT as known at the cutoff, MW (from outages_day_ahead).',
        'unavailable_nuclear_mw': 'Nuclear capacity out per REMIT as known at the cutoff, MW.',
        'unavailable_wind_mw': 'Wind capacity out per REMIT as known at the cutoff, MW.',
        'unavailable_other_mw': 'Other capacity out per REMIT as known at the cutoff, MW.',
        'active_outage_notices': 'Active REMIT outage messages for the day, as known at the cutoff.',
        'renewable_share_d1_until_cutoff': 'Renewable share on the day before target_date, over the periods that ended before the cutoff, 0-1.',
        'd1_periods_until_cutoff': 'Periods of the day before that had ended by the cutoff.',
        'renewable_share_lag_2d': 'Renewable share two days before target_date, 0-1. NULL if that day was incomplete. Required for is_trainable.',
        'renewable_share_lag_7d': 'Renewable share seven days before target_date, 0-1. NULL if that day was incomplete.',
        'target_renewable_share': 'The label: the renewable share actually observed on target_date, 0-1 (generation_daily.renewable_share).',
        'target_renewable_share_incl_embedded': 'The observed renewable share including embedded wind and solar, 0-1.',
        'target_is_complete': 'True when target_date has every settlement period, so the label can be trusted.',
        'is_trainable': 'True when the label is complete and the required features are present. Train and evaluate only on these rows.',
    },
}

_FUEL_COLUMN = re.compile(r'fuel_([a-z0-9]+)_mw')
_POINT_COLUMN = re.compile(r'(\w+)_wx_(wind_100m_kmh|radiation_wm2)')
_POINT_NAMES = {name for name, _, _ in WEATHER_POINTS}
_POINT_MEASURES = {'wind_100m_kmh': 'forecast wind speed at 100 m, km/h', 'radiation_wm2': 'forecast solar radiation, W/m2'}


def describe(table, column):
    """The description of a gold column, or None if there isn't one."""
    found = TABLES.get(table, {}).get(column) or COMMON.get(column)
    if found:
        return found
    fuel = _FUEL_COLUMN.fullmatch(column)
    if fuel and fuel.group(1).upper() in KNOWN_FUEL_TYPES:
        code = fuel.group(1).upper()
        if code.startswith('INT'):
            return f'Flow over {FUEL_NAMES[code]}, MW: positive = import to GB. FUELHH code {code}.'
        return f'Generation from {FUEL_NAMES[code]}, MW. FUELHH code {code}.'
    point = _POINT_COLUMN.fullmatch(column)
    if point and point.group(1) in _POINT_NAMES:
        return f'Day-ahead {_POINT_MEASURES[point.group(2)]}, at the {point.group(1)} point, daily mean.'
    return None


def undocumented(table, columns):
    return [c for c in columns if describe(table, c) is None]


def with_comments(df, table):
    """The same DataFrame, with each column's description in its metadata; Unity Catalog shows it as the comment."""
    return df.select(*[F.col(f'`{c}`').alias(c, metadata={'comment': d}) if (d := describe(table, c)) else F.col(f'`{c}`')
                       for c in df.columns])
