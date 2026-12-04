"""Producer settings, read from environment variables (defaults and descriptions in .env.example)."""
import os
from dataclasses import dataclass
from datetime import date


def _env(name, default=None):
    """An environment variable's value, treating unset and empty ('') the same: use the default."""
    value = os.getenv(name)
    return value if value not in (None, '') else default


@dataclass(frozen=True)
class Settings:
    """Everything the producer needs; frozen so nothing changes it mid-run."""
    api_url: str
    kafka_bootstrap: str
    topic: str
    topic_partitions: int
    topic_replication: int
    checkpoint_path: str
    backfill_start: date | None
    initial_lookback_days: int
    revision_lookback_days: int
    chunk_days: int
    poll_interval_seconds: int
    log_level: str
    status_path: str
    alert_state_path: str
    alert_webhook_url: str | None
    freshness_max_age_minutes: int
    max_minutes_since_success: int
    alert_repeat_hours: float


def load_settings():
    backfill = _env('BACKFILL_START')
    chunk_days = int(_env('CHUNK_DAYS', 7))
    if not 1 <= chunk_days <= 7:
        # Elexon rejects ranges over 7 days (inclusive of both ends)
        raise ValueError('CHUNK_DAYS must be between 1 and 7')

    return Settings(
        api_url=_env('API_URL', 'https://data.elexon.co.uk/bmrs/api/v1/datasets/FUELHH'),
        kafka_bootstrap=_env('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092'),
        topic=_env('KAFKA_TOPIC', 'elexon.fuelhh'),
        topic_partitions=int(_env('KAFKA_TOPIC_PARTITIONS', 3)),
        topic_replication=int(_env('KAFKA_TOPIC_REPLICATION', 1)),
        # Last settlement date fully delivered to Kafka
        checkpoint_path=_env('CHECKPOINT_PATH', 'state/checkpoint.json'),
        # First run only: where the history starts
        backfill_start=date.fromisoformat(backfill) if backfill else None,
        initial_lookback_days=int(_env('INITIAL_LOOKBACK_DAYS', 7)),
        # Recent days re-fetched every run, because Elexon revises them
        revision_lookback_days=int(_env('REVISION_LOOKBACK_DAYS', 2)),
        chunk_days=chunk_days,
        # Pause between passes when running without --once (30 minutes, Elexon's update rhythm)
        poll_interval_seconds=int(_env('POLL_INTERVAL_SECONDS', 1800)),
        log_level=_env('LOG_LEVEL', 'INFO'),
        # Freshness monitoring (freshness.py): what the producer last published, and the alerts already sent
        status_path=_env('STATUS_PATH', 'state/status.json'),
        alert_state_path=_env('ALERT_STATE_PATH', 'state/alert_state.json'),
        alert_webhook_url=_env('ALERT_WEBHOOK_URL'),
        # Half-hour period + Elexon's publishing lag + one 30-minute poll gap, with margin
        freshness_max_age_minutes=int(_env('FRESHNESS_MAX_AGE_MINUTES', 90)),
        # Two missed polls plus margin
        max_minutes_since_success=int(_env('MAX_MINUTES_SINCE_SUCCESS', 75)),
        alert_repeat_hours=float(_env('ALERT_REPEAT_HOURS', 4)),
    )
