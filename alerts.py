"""Where freshness alerts go: always the log, and a Slack/Teams-style incoming webhook if ALERT_WEBHOOK_URL is set."""
import logging

import requests

log = logging.getLogger(__name__)


def make_notifier(webhook_url=None, post=requests.post):
    """Return notify(message). Always logs; also posts {"text": message} to a Slack/Teams-style
    incoming webhook when ALERT_WEBHOOK_URL is set."""
    def notify(message):
        log.warning('ALERT %s', message)
        if not webhook_url:
            return
        try:
            response = post(webhook_url, json={'text': message}, timeout=10)
            response.raise_for_status()
        except requests.RequestException as exc:
            # A broken webhook must not crash ingestion; the log line above still records the alert
            log.error('Alert webhook failed: %s', exc)
    return notify
