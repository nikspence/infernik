"""Opt-in content logging, separate from performance telemetry."""
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import re
import sqlite3
from time import time, time_ns
from uuid import uuid4


@dataclass(frozen=True)
class TranscriptPolicy:
    max_bytes: int = 64 * 1024 * 1024
    retention_days: int = 30
    max_archives: int = 10

    def __post_init__(self):
        if min(self.max_bytes, self.retention_days, self.max_archives) < 1:
            raise ValueError("Conversation log size, retention days, and archive count must be positive.")


class Transcripts:
    def __init__(self, path, policy):
        self.path = path
        self.policy = policy
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        self._write(b"")

    def event(self, name, **fields):
        entry = dict(schema=1, timestamp=datetime.now(timezone.utc).isoformat(), event=name, **fields)
        self._write((json.dumps(entry, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8"))

    def _write(self, data):
        # Separate model sessions can run in different processes. Serialize
        # rotation, pruning and appending with an OS-backed SQLite lock.
        with closing(sqlite3.connect(self.path.with_suffix(".lock.sqlite3"), timeout=30)) as lock:
            lock.execute("BEGIN IMMEDIATE")
            cutoff = time() - self.policy.retention_days * 86400
            pattern = re.compile(re.escape(self.path.stem) + r"\.(\d+)\.(\d{6})\.[0-9a-f]{32}\.jsonl")
            archives = []
            for path in self.path.parent.glob(f"{self.path.stem}.*.jsonl"):
                match = pattern.fullmatch(path.name)
                if match:
                    archives.append((int(match[1]) * 1_000_000 + int(match[2]), path))
            if self.path.exists():
                current = self.path.stat()
                with self.path.open("rb") as active:
                    header = active.read(128)
                today = datetime.now(timezone.utc).date().isoformat().encode()
                new_day = b'"timestamp":"' + today not in header
                if current.st_mtime < cutoff:
                    self.path.unlink()
                elif data and current.st_size and (new_day or current.st_size + len(data) > self.policy.max_bytes):
                    # The Windows clock can return the same timestamp on
                    # consecutive writes. Keep ordering monotonic under lock.
                    stamp = max(time_ns() // 1000, max((stamp for stamp, _ in archives), default=0) + 1)
                    seconds, micros = divmod(stamp, 1_000_000)
                    archive = self.path.with_name(f"{self.path.stem}.{seconds}.{micros:06d}.{uuid4().hex}.jsonl")
                    self.path.rename(archive)
                    archives.append((stamp, archive))
            for index, (_, path) in enumerate(sorted(archives, reverse=True)):
                if index >= self.policy.max_archives or path.stat().st_mtime < cutoff:
                    path.unlink()
            if data:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o600)
                with os.fdopen(fd, "ab") as output:
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
