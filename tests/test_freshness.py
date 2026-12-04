"""Producer-side freshness checks and alerting (freshness.py, alerts.py)."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from alerts import make_notifier  # noqa: E402
from freshness import RunStats, SourceSLA, check_and_alert, evaluate, latest_event_time, record_run  # noqa: E402

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
SLA = SourceSLA('elexon-fuelhh', max_event_age=timedelta(minutes=90), max_since_success=timedelta(minutes=75))


def healthy(**overrides):
    entry = {'latest_event_time': (NOW - timedelta(minutes=40)).isoformat(),
             'last_success_at': (NOW - timedelta(minutes=5)).isoformat(), 'last_run_published': 1000}
    entry.update(overrides)
    return entry


def test_latest_event_time_picks_the_newest_and_skips_bad_values():
    records = [{'startTime': '2026-12-04T10:00:00Z'}, {'startTime': '2026-12-04T11:00:00Z'},
               {'startTime': 'garbage'}, {}, 'not a dict']
    assert latest_event_time(records) == datetime(2026, 12, 4, 11, 0, tzinfo=timezone.utc)
    assert latest_event_time([]) is None


def test_healthy_source_passes():
    assert evaluate(healthy(), SLA, NOW) == []


def test_stale_readings_are_flagged():
    [problem] = evaluate(healthy(latest_event_time=(NOW - timedelta(hours=2)).isoformat()), SLA, NOW)
    assert problem.startswith('stale') and '2h00m old' in problem


def test_failing_runs_are_flagged_with_the_last_error():
    [problem] = evaluate(healthy(last_success_at=(NOW - timedelta(hours=3)).isoformat(), last_error='503 from API'),
                         SLA, NOW)
    assert 'no successful run' in problem and '503 from API' in problem


def test_nothing_recorded_is_two_problems():
    assert len(evaluate({}, SLA, NOW)) == 2


def test_record_run_keeps_the_newest_reading_across_a_failed_run(tmp_path):
    path = str(tmp_path / 'status.json')
    latest = NOW - timedelta(minutes=30)
    record_run(path, 'src', NOW, RunStats(10, latest))
    record_run(path, 'src', NOW + timedelta(minutes=30), RunStats(), error=RuntimeError('boom'))
    entry = json.loads(Path(path).read_text())['src']
    assert entry['last_success_at'] == NOW.isoformat()
    assert entry['last_error'] == 'boom'
    assert entry['latest_event_time'] == latest.isoformat()


def run_check(tmp_path, entry, now=NOW, probe=None):
    status_path, alert_path = tmp_path / 'status.json', tmp_path / 'alerts.json'
    status_path.write_text(json.dumps({'elexon-fuelhh': entry}))
    sent = []
    results = check_and_alert(str(status_path), str(alert_path), [SLA], now, sent.append,
                              repeat_after=timedelta(hours=4), upstream_probe=probe)
    return results, sent


def test_alert_once_then_remind_then_recover(tmp_path):
    stale = healthy(latest_event_time=(NOW - timedelta(hours=3)).isoformat())
    _, sent = run_check(tmp_path, stale)
    assert len(sent) == 1 and 'FAILING' in sent[0]

    _, sent = run_check(tmp_path, stale, now=NOW + timedelta(minutes=30))
    assert sent == []  # still failing, reminder not due yet

    _, sent = run_check(tmp_path, stale, now=NOW + timedelta(hours=4))
    assert len(sent) == 1

    later = NOW + timedelta(hours=4, minutes=30)
    fresh = healthy(latest_event_time=(later - timedelta(minutes=30)).isoformat(), last_success_at=later.isoformat())
    _, sent = run_check(tmp_path, fresh, now=later)
    assert len(sent) == 1 and 'RECOVERED' in sent[0]


def test_no_alert_when_healthy(tmp_path):
    results, sent = run_check(tmp_path, healthy())
    assert results == {'elexon-fuelhh': []} and sent == []


@pytest.mark.parametrize('upstream,expected', [
    (NOW - timedelta(minutes=30), 'the fault is in Pulse'),
    (NOW - timedelta(hours=5), 'the provider is late too'),
])
def test_upstream_probe_says_who_is_late(tmp_path, upstream, expected):
    _, sent = run_check(tmp_path, healthy(latest_event_time=(NOW - timedelta(hours=3)).isoformat()),
                        probe=lambda _: upstream)
    assert expected in sent[0]


def test_a_failing_probe_does_not_stop_the_alert(tmp_path):
    def broken(_):
        raise requests.ConnectionError('down')
    _, sent = run_check(tmp_path, healthy(latest_event_time=None), probe=broken)
    assert len(sent) == 1 and 'probe failed' in sent[0]


class FakeResponse:
    def __init__(self, ok=True):
        self.ok = ok

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError('500')


def test_notifier_posts_to_the_webhook():
    calls = []
    notify = make_notifier('https://hooks.example/x', post=lambda url, json, timeout: calls.append(json) or FakeResponse())
    notify('hello')
    assert calls == [{'text': 'hello'}]


def test_notifier_survives_a_broken_webhook():
    make_notifier('https://hooks.example/x', post=lambda *a, **k: FakeResponse(ok=False))('hello')  # must not raise
