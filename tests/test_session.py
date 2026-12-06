import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from infernik.runtime import InferenceError, Result, parse_messages
from infernik.session import Session
from infernik.store import ModelSpec
from infernik.telemetry import Telemetry


class Worker:
    device = "cpu"

    def resources(self):
        return {"rss_bytes": 10}

    def stream(self, messages, max_tokens, cancel):
        self.cancel = cancel
        yield "hello"
        yield Result(3, 4, 2.0, 8.0, "stop")


class SessionTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "metrics.jsonl"
        self.session = Session(SimpleNamespace(spec=ModelSpec("tiny", "hf", "org/tiny", "fixed")),
                               Worker(), Telemetry(self.path))

    def test_logs_metrics_without_chat(self):
        list(self.session.stream([{"role": "user", "content": "secret prompt"}], 4))
        log = self.path.read_text()
        self.assertNotIn("secret prompt", log)
        self.assertNotIn("hello", log)
        row = json.loads(log.splitlines()[-1])
        self.assertEqual(row["prompt_tokens"], 3)
        self.assertEqual(row["decode_tokens_per_second"], 500)

    def test_cancels_and_releases_on_disconnect(self):
        stream = self.session.stream([], 8)
        next(stream)
        with self.assertRaisesRegex(InferenceError, "busy"):
            next(self.session.stream([], 8))
        stream.close()
        self.assertTrue(self.session.worker.cancel.is_set())
        self.assertEqual(json.loads(self.path.read_text().splitlines()[-1])["status"], "cancelled")
        self.assertEqual(len(list(self.session.stream([], 8))), 2)

    def test_rejects_remote_images_and_text_only_images(self):
        message = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://example.org/a.jpg"}}]}]
        with self.assertRaisesRegex(InferenceError, "attachments"):
            parse_messages(message, True)
        with self.assertRaisesRegex(InferenceError, "vision"):
            parse_messages(message, False)
