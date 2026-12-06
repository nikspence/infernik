import http.client
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest

from infernik.http import LocalServer
from infernik.runtime import Result
from infernik.session import Session
from infernik.store import ModelSpec, Store
from infernik.telemetry import Telemetry


class Worker:
    device = "cpu"

    def resources(self):
        return {"rss_bytes": 1}

    def stream(self, messages, max_tokens, cancel):
        yield None
        yield "Hello"
        yield Result(3, 1, 1, 2, "stop")


class HTTPTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        model = SimpleNamespace(spec=ModelSpec("chat", "hf", "org/chat", "fixed", "vision"))
        session = Session(model, Worker(), Telemetry(Path(temp.name) / "inference.jsonl"))
        self.store = Store(Path(temp.name) / "store")
        self.server = LocalServer(0, session, self.store)
        self.thread = Thread(target=self.server.serve_forever)
        self.thread.start()
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, *, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request(method, path, body, headers or {})
            response = conn.getresponse()
            return response.status, response.read().decode()
        finally:
            conn.close()

    def test_browser_assets_and_model_discovery(self):
        self.assertIn("Local chat", self.request("GET", "/")[1])
        self.assertIn("/v1/chat/completions", self.request("GET", "/app.js")[1])
        self.assertEqual(json.loads(self.request("GET", "/v1/models")[1])["data"][0]["task"], "vision")

    def test_rejects_external_origin_and_host(self):
        for headers in ({"Host": "example.org"}, {"Origin": "http://example.org"}):
            self.assertEqual(self.request("GET", "/v1/models", headers=headers)[0], 403)

    def test_streaming_and_non_streaming(self):
        payload = {"model": "chat", "messages": [{"role": "user", "content": "hi"}]}
        for streaming in (True, False):
            payload.update(stream=streaming, stream_options={"include_usage": True})
            code, body = self.request("POST", "/v1/chat/completions", body=json.dumps(payload),
                                      headers={"Content-Type": "application/json"})
            self.assertEqual(code, 200)
            if streaming:
                self.assertIn("data: [DONE]", body)
                self.assertIn('"completion_tokens": 1', body)
                self.assertIn('"content": "Hello"', body)
            else:
                result = json.loads(body)
                self.assertEqual(result["choices"][0]["message"]["content"], "Hello")
                self.assertEqual(result["usage"]["total_tokens"], 4)

    def test_settings_round_trip_and_validation(self):
        status, body = self.request("GET", "/api/settings")
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(body)["settings"]["log_conversations"])
        headers = {"Content-Type": "application/json"}
        changed = {"max_tokens": 15, "log_conversations": True}
        status, _ = self.request("POST", "/api/settings", body=json.dumps(changed), headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(self.store.settings().max_tokens, 15)
        self.assertTrue(self.store.settings().log_conversations)
        status, _ = self.request("POST", "/api/settings", body='{"port":0,"max_tokens":60}', headers=headers)
        self.assertEqual(status, 400)
        self.assertEqual(self.store.settings().max_tokens, 15)
