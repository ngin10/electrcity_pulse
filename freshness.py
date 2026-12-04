"""Producer-side freshness: is the newest reading Pulse has published recent enough, per source?

The lakehouse health check runs once a day; this one runs after every 30-minute poll, so a stalled source is
noticed within the hour instead of the next morning. Two files:
- status file: written by the producer after every run (what it last published, and when the run succeeded)
- alert-state file: written only by the check, so a cron-run check never clobbers the producer's status

Alerts fire when a source goes from OK to failing, every ALERT_REPEAT_HOURS while it stays failing, and once
on recovery. A failing alert also asks the source for its own newest reading, so it says whether the
provider is late (nothing to fix) or Pulse is (something to fix).
"""
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceSLA:
    name: str
    # Newest published reading vs now. A FUELHH half hour is published shortly after it ends, and the producer
    # polls every POLL_INTERVAL_SECONDS: the limit has to cover the period, the publishing lag and one poll gap
    max_event_age: timedelta
    # Time since the last run that finished without error
    max_since_success: timedelta


def build_slas(settings):
    """One entry per source the producer publishes. Add new sources here."""
    return [SourceSLA('elexon-fuelhh', timedelta(minutes=settings.freshness_max_age_minutes),
                      timedelta(minutes=settings.max_minutes_since_success))]


def parse_ts(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        ts = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def latest_event_time(records):
    """Newest startTime across Elexon records, or None."""
    times = [parse_ts(r.get('startTime')) for r in records if isinstance(r, dict)]
    times = [t for t in times if t]
    return max(times) if times else None


# --- Persistence ------------------------------------------------------------------------------------------

def _load(path):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def _save(path, data):
    """Write to a temporary file, then swap it in: a crash mid-write never leaves a corrupt file."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp_path = f'{path}.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


@dataclass
class RunStats:
    """What one producer run published, filled in window by window so a failed run still records its progress."""
    published: int = 0
    latest_event: datetime | None = None

    def add(self, published, latest):
        self.published += published
        if latest and (self.latest_event is None or latest > self.latest_event):
            self.latest_event = latest


def record_run(path, source, now, stats, error=None):
    status = _load(path)
    entry = status.setdefault(source, {})
    entry['last_run_at'] = now.isoformat()
    entry['last_run_published'] = stats.published
    if error is None:
        entry['last_success_at'] = now.isoformat()
        entry.pop('last_error', None)
    else:
        entry['last_failure_at'] = now.isoformat()
        entry['last_error'] = str(error)[:500]
    # Never move backwards: a run that re-fetched only old days must not make the source look older
    previous = parse_ts(entry.get('latest_event_time'))
    if stats.latest_event and (previous is None or stats.latest_event > previous):
        entry['latest_event_time'] = stats.latest_event.isoformat()
    _save(path, status)


# --- Checks -----------------------------------------------------------------------------------------------

def _age(delta):
    minutes = int(delta.total_seconds() // 60)
    return f'{minutes // 60}h{minutes % 60:02d}m'


def evaluate(entry, sla, now):
    """Problems with one source; empty means healthy."""
    problems = []
    latest = parse_ts(entry.get('latest_event_time'))
    if latest is None:
        problems.append('no readings published yet')
    elif now - latest > sla.max_event_age:
        problems.append(f'stale: newest reading starts {latest:%Y-%m-%d %H:%M}Z, {_age(now - latest)} old '
                        f'(limit {_age(sla.max_event_age)})')

    last_ok = parse_ts(entry.get('last_success_at'))
    if last_ok is None:
        problems.append('no successful run recorded')
    elif now - last_ok > sla.max_since_success:
        message = f'no successful run for {_age(now - last_ok)} (limit {_age(sla.max_since_success)})'
        if entry.get('last_error'):
            message += f'; last error: {entry["last_error"]}'
        problems.append(message)
    return problems


def _describe_upstream(probe, sla, now):
    try:
        upstream = probe(sla.name)
    except Exception as exc:  # the probe only helps diagnosis; it must never stop the alert going out
        return f'upstream probe failed: {exc}'
    if upstream is None:
        return 'upstream returned no readings'
    verdict = ('the provider is late too' if now - upstream > sla.max_event_age
               else 'the provider is up to date, so the fault is in Pulse')
    return f'upstream newest reading starts {upstream:%Y-%m-%d %H:%M}Z: {verdict}'


def check_and_alert(status_path, alert_state_path, slas, now, notify, repeat_after=timedelta(hours=4),
                    upstream_probe=None):
    """Check every source and notify on changes. Returns {source: problems}."""
    status, alert_state = _load(status_path), _load(alert_state_path)
    results = {}
    for sla in slas:
        problems = evaluate(status.get(sla.name, {}), sla, now)
        results[sla.name] = problems
        state = alert_state.setdefault(sla.name, {'state': 'ok'})
        was_failing = state.get('state') == 'failing'
        if problems:
            log.warning('Freshness check failed for %s: %s', sla.name, '; '.join(problems))
            last_alert = parse_ts(state.get('alerted_at'))
            if not was_failing or last_alert is None or now - last_alert >= repeat_after:
                lines = [f'[Pulse] {sla.name} FAILING', *[f'- {p}' for p in problems]]
                if upstream_probe:
                    lines.append(f'- {_describe_upstream(upstream_probe, sla, now)}')
                notify('\n'.join(lines))
                state['alerted_at'] = now.isoformat()
            state.setdefault('failing_since', now.isoformat())
            state['state'] = 'failing'
        else:
            if was_failing:
                notify(f'[Pulse] {sla.name} RECOVERED (failing since {state.get("failing_since")})')
            alert_state[sla.name] = {'state': 'ok'}
    _save(alert_state_path, alert_state)
    return results
