import http.client
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace
import unittest

from infernik.http import LocalServer
from infernik.runtime import Result
from infernik.session import Session
from infernik.store import ModelSpec, Store
from infernik.telemetry import Telemetry
from test_tool_calls import CHAT_TOOL, RESPONSE_TOOL


class Worker:
    device = "cpu"

    def __init__(self):
        self.finish_reason = "stop"

    def resources(self):
        return {"rss_bytes": 1}

    def stream(self, messages, max_tokens, cancel):
        self.messages = messages
        self.max_tokens = max_tokens
        yield None
        yield "Hello"
        yield Result(3, 1, 1, 2, self.finish_reason)


class ToolWorker(Worker):
    tool_capable = True

    def stream(self, messages, max_tokens, cancel, *, tools=None):
        if messages[-1]["role"] == "tool":
            yield "I got " + messages[-1]["content"]
        else:
            yield 'Let me check. <tool_call>{"name":"lookup_color","arguments":{}}</tool_call>'
        yield Result(3, 9, 1, 2, "stop")


class HTTPTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        model = SimpleNamespace(spec=ModelSpec("chat", "hf", "org/chat", "fixed", "vision"))
        self.worker = Worker()
        session = Session(model, self.worker, Telemetry(Path(temp.name) / "inference.jsonl"))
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

    def test_browser_model_lifecycle_and_source_ownership(self):
        path = self.store.home / "local"
        path.mkdir()
        (path / "config.json").write_text("{}")
        (path / "model.safetensors").write_bytes(b"fixture")
        root = self.store.home / "other-volume"

        def perform(operation, **kwargs):
            code, body = self.request("POST", "/api/model-jobs",
                                      body=json.dumps(dict(operation=operation, **kwargs)),
                                      headers={"Content-Type": "application/json"})
            self.assertEqual(code, 202, body)
            job = json.loads(body)["id"]
            end = monotonic() + 5
            while monotonic() < end:
                _, raw = self.request("GET", "/api/model-jobs/" + job)
                row = json.loads(raw)
                if row["status"] != "running":
                    return row
                sleep(.01)
            self.fail("Model job did not finish.")

        self.assertEqual(perform("register", alias="ref", source=str(path))["status"], "complete")
        self.assertEqual(perform("remove", alias="ref")["status"], "complete")
        self.assertTrue((path / "model.safetensors").is_file())
        imported = perform("import", alias="managed", source=str(path))
        self.assertEqual(imported["status"], "complete", imported)
        self.assertFalse(self.store.get("managed").spec.use_hub_kernels)
        changed = perform("configure-transformers", alias="managed", use_hub_kernels=True)
        self.assertEqual(changed["settings"], {"use_hub_kernels": True})
        self.assertTrue(Store(self.store.home).get("managed").spec.use_hub_kernels)
        self.assertEqual(perform("remove", alias="managed")["status"], "failed")
        moved = perform("move", alias="managed", storage=str(root))
        self.assertEqual(moved["status"], "complete", moved)
        self.assertFalse(Path(imported["path"]).exists())
        self.assertEqual(Path(moved["path"]).parent, root)
        self.assertTrue(self.store.get("managed").spec.use_hub_kernels)
        changed = perform("configure-transformers", alias="managed", use_hub_kernels=False)
        self.assertEqual(changed["settings"], {"use_hub_kernels": False})
        self.assertEqual(perform("remove", alias="managed", confirmed=True)["status"], "complete")
        self.assertFalse(Path(moved["path"]).exists())
        self.assertEqual(json.loads(self.request("GET", "/api/models")[1])["models"], [])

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

    def responses(self, **payload):
        return self.request("POST", "/v1/responses", body=json.dumps(dict(model="chat", **payload)),
                            headers={"Content-Type": "application/json"})

    def test_responses_text_and_image_message(self):
        url = "data:image/png;base64,AAAA"
        code, body = self.responses(input=[{"role": "user", "content": [
            {"type": "input_text", "text": "Describe this."},
            {"type": "input_image", "image_url": url, "detail": "auto"},
        ]}], instructions="Be brief.", max_output_tokens=23, store=False)
        self.assertEqual(code, 200)
        result = json.loads(body)
        self.assertEqual((result["object"], result["status"]), ("response", "completed"))
        self.assertEqual(result["output"][0]["content"][0]["text"], "Hello")
        self.assertEqual(result["usage"]["input_tokens"], 3)
        self.assertEqual(self.worker.max_tokens, 23)
        self.assertEqual(self.worker.messages[0], {"role": "system", "content": "Be brief."})
        self.assertEqual(self.worker.messages[1]["content"][1]["image_url"]["url"], url)

    def test_responses_stream_lifecycle_and_limit(self):
        self.worker.finish_reason = "length"
        code, body = self.responses(input="Hello", max_output_tokens=1, stream=True)
        self.assertEqual(code, 200)
        events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
        self.assertEqual([event["sequence_number"] for event in events], list(range(len(events))))
        self.assertEqual(events[0]["type"], "response.created")
        self.assertIn("response.output_text.delta", [event["type"] for event in events])
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertEqual(events[-1]["response"]["incomplete_details"]["reason"], "max_output_tokens")
        self.assertEqual(events[-1]["response"]["output"][0]["content"][0]["text"], "Hello")

    def test_responses_rejects_unsupported_features(self):
        for extra in ({"previous_response_id": "resp_123"}, {"store": True},
                      {"tools": [{"type": "web_search"}]}, {"text": {"format": {}}}):
            with self.subTest(extra=extra):
                code, _ = self.responses(input="Hello", **extra)
                self.assertEqual(code, 400)
        code, _ = self.responses(input=[{"role": "user", "content": [
            {"type": "input_image", "image_url": "https://example.org/image.png"},
        ]}])
        self.assertEqual(code, 400)

    def test_tool_request_on_incompatible_model_is_rejected(self):
        status, body = self.responses(input="Check.", tools=[RESPONSE_TOOL])
        self.assertEqual(status, 400)
        self.assertIn("does not support tool calling", body)

    def test_chat_tool_round_trip_and_stream(self):
        self.server.session.worker = ToolWorker()
        messages = [{"role": "user", "content": "Look it up."}]
        headers = {"Content-Type": "application/json"}
        payload = {"model": "chat", "messages": messages, "tools": [CHAT_TOOL]}
        code, body = self.request("POST", "/v1/chat/completions", body=json.dumps(payload), headers=headers)
        self.assertEqual(code, 200)
        choice = json.loads(body)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        call, = choice["message"]["tool_calls"]
        self.assertEqual(call["function"]["arguments"], "{}")
        result = {"role": "tool", "tool_call_id": call["id"], "content": "green"}
        follow = dict(payload, messages=messages + [choice["message"], result])
        code, body = self.request("POST", "/v1/chat/completions", body=json.dumps(follow), headers=headers)
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "I got green")
        code, body = self.request("POST", "/v1/chat/completions", body=json.dumps(dict(payload, stream=True)), headers=headers)
        self.assertEqual(code, 200)
        self.assertIn('"finish_reason": "tool_calls"', body)
        self.assertIn('"arguments": "{}"', body)
        self.assertNotIn("<tool_call>", body)

    def test_responses_tool_items_and_replay(self):
        self.server.session.worker = ToolWorker()
        code, body = self.responses(input="Look it up.", tools=[RESPONSE_TOOL], stream=True)
        self.assertEqual(code, 200)
        events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
        output = events[-1]["response"]["output"]
        self.assertEqual([item["type"] for item in output], ["message", "function_call"])
        call = output[-1]
        done, = [event for event in events if event["type"] == "response.function_call_arguments.done"]
        self.assertEqual((done["item_id"], done["arguments"]), (call["id"], call["arguments"]))
        transcript = [{"role": "user", "content": "Look it up."}, *output]
        code, body = self.responses(input=transcript + [{"type": "function_call_output",
                                                       "call_id": call["call_id"], "output": "green"}])
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["output"][0]["content"][0]["text"], "I got green")
        code, _ = self.responses(input=transcript + [{"type": "function_call_output",
                                                    "call_id": "wrong", "output": "green"}])
        self.assertEqual(code, 400)
