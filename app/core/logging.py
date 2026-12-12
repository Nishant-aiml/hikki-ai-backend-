"""Structured logging setup.

Dev: human-readable console format. Prod: single-line JSON so log
aggregators (CloudWatch/Loki/whatever Cerevora's infra ends up using) can
parse it without a custom grok pattern.
"""
import json
import logging
import sys
from datetime import datetime, timezone

from app.core.config import get_settings


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging() -> None:
    settings = get_settings()
    root = logging.getLogger()
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    if settings.APP_ENV == "prod":
        handler.setFormatter(JSONFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"))

    root.addHandler(handler)
    root.setLevel(logging.INFO if settings.APP_ENV != "dev" else logging.DEBUG)

    # Quiet noisy third-party loggers — dev's root DEBUG level is for OUR OWN app.* loggers,
    # not these. `websockets` in particular dumps every raw frame (i.e. every ~20ms audio
    # chunk of a live voice call) at DEBUG, which drowns out anything actually useful during
    # a live voice-call debugging session — found live 2026-09-27 while chasing a real
    # latency complaint, the frame-dump noise was making it impossible to see what was
    # actually slow.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("websockets").setLevel(logging.WARNING)
    logging.getLogger("websockets.client").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine.Engine").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
