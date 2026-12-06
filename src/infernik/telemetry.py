"""Versioned JSON Lines events intended for local analysis."""
from datetime import datetime, timezone
import json
from threading import Lock


class Telemetry:
    def __init__(self, path):
        self.path = path
        self.lock = Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, name, **data):
        row = dict(schema=1, timestamp=datetime.now(timezone.utc).isoformat(), event=name, **data)
        with self.lock, self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
