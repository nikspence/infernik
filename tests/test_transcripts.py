import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from infernik.session import Session
from infernik.store import ModelSpec
from infernik.telemetry import Telemetry
from infernik.transcripts import TranscriptPolicy, Transcripts
from test_session import Worker


class TranscriptTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "chat.jsonl"
        self.metrics = self.path.with_name("metrics.jsonl")
        self.installation = SimpleNamespace(spec=ModelSpec("tiny", "hf", "org/tiny", "fixed"))
        self.messages = [{"role": "user", "content": [
            {"type": "text", "text": "private prompt"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ]}]

    def test_logging_is_opt_in_and_contents_are_separate(self):
        session = Session(self.installation, Worker(), Telemetry(self.metrics))
        list(session.stream(self.messages, 4))
        self.assertFalse(self.path.exists())
        session.transcripts = Transcripts(self.path, TranscriptPolicy())
        list(session.stream(self.messages, 4, "req-1", principal="user-7"))
        request, reply = map(json.loads, self.path.read_text().splitlines())
        self.assertEqual(request["messages"], self.messages)
        self.assertEqual(request["principal"], "user-7")
        self.assertEqual(reply["reply"], "hello")
        self.assertEqual(reply["request_id"], request["request_id"])
        self.assertNotIn("private prompt", self.metrics.read_text())
        self.assertNotIn("data:image", self.metrics.read_text())

    def test_cancel_preserves_partial_reply(self):
        transcripts = Transcripts(self.path, TranscriptPolicy())
        session = Session(self.installation, Worker(), Telemetry(self.metrics), transcripts)
        events = session.stream(self.messages, 4)
        self.assertEqual(next(events), "hello")
        events.close()
        reply = json.loads(self.path.read_text().splitlines()[-1])
        self.assertEqual((reply["status"], reply["reply"]), ("cancelled", "hello"))

    def test_size_rotation_and_age_pruning(self):
        policy = TranscriptPolicy(max_bytes=100, retention_days=1, max_archives=1)
        transcripts = Transcripts(self.path, policy)
        with patch("infernik.transcripts.time_ns", return_value=int(time() * 1_000_000_000)):
            for count in range(3):
                transcripts.event("test", value=str(count) * 200)
        archives = list(self.path.parent.glob("chat.*.jsonl"))
        self.assertEqual(len(archives), 1)
        self.assertEqual(json.loads(archives[0].read_text())["value"], "1" * 200)
        self.assertEqual(json.loads(self.path.read_text())["value"], "2" * 200)
        old = time() - 2 * 86400
        os.utime(archives[0], (old, old))
        os.utime(self.path, (old, old))
        Transcripts(self.path, policy)
        self.assertFalse(archives[0].exists())
        self.assertFalse(self.path.exists())
