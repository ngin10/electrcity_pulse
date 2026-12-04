"""The silver freshness SLAs (databricks/src/pulse/data_freshness.py): plain Python, no Spark."""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'databricks' / 'src'))

from pulse.data_freshness import FRESHNESS, describe_breach, grade  # noqa: E402

FUELHH = next(sla for sla in FRESHNESS if sla.table == 'fuelhh')


def test_one_sla_per_table_each_with_a_reason():
    tables = [sla.table for sla in FRESHNESS]
    assert len(tables) == len(set(tables))
    assert all(sla.why and sla.max_age_hours > 0 for sla in FRESHNESS)


def test_grade():
    assert grade(None, FUELHH) == 'no_data'
    assert grade(FUELHH.max_age_hours, FUELHH) == 'ok'
    assert grade(FUELHH.max_age_hours + 0.1, FUELHH) == 'stale'


def test_breach_message_says_how_old_and_why():
    message = describe_breach(FUELHH, datetime(2026, 12, 3, 5, 30), 26.0)
    assert 'silver.fuelhh' in message and '26.0h old' in message and 'limit 24h' in message
    assert 'no rows' in describe_breach(FUELHH, None, None)
