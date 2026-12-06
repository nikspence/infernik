import http.client
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest

from infernik.gateway import Gateway
from infernik.runtime import Result
from infernik.server_state import ServerState
from infernik.systemone import DecisionResult


class FixtureWorker:
    def __init__(self, home, deployment, policy):
        self.deployment = deployment
        self.cancel = Event()
        self.calls = []

    def snapshot(self):
        return {"status": "ready", "tool_calling": False, "system_one": True}

    def stream(self, **request):
        self.calls.append(request)
        if request.get("operation") == "decision":
            yield DecisionResult({"model": self.deployment.model,
                                  "answers": {"fixture": {"type": "noul", "noul": .9}},
                                  "usage": {"input_tokens": 6, "output_tokens": 0}})
            return
        yield "hello"
        yield Result(4, 1, 1, 2, "stop")

    def close(self):
        self.cancel.set()


class GatewayTest(unittest.TestCase):
    public_origin = None

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.state = ServerState(Path(temp.name) / "server")
        checkpoint = Path(temp.name) / "src"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{}")
        (checkpoint / "model.safetensors").touch()
        for alias in ("one", "two"):
            self.state.store.register(alias, checkpoint)
            self.state.deploy(alias, "cpu", 1)
        self.alice = self.state.issue("alice")
        self.bob = self.state.issue("bob")
        self.admin = self.state.issue("root", admin=True)
        self.state.grant("alice", "one")
        self.state.grant("bob", "two")
        self.server = Gateway(0, self.state, None, public_origin=self.public_origin, worker_factory=FixtureWorker)
        thread = Thread(target=self.server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, path, key=None, data=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            headers.update({"Authorization": f"Bearer {key}"} if key else {})
            if data is not None:
                headers["Content-Type"] = "application/json"
            conn.request("POST" if data is not None else "GET", path,
                         body=json.dumps(data) if data is not None else None, headers=headers)
            response = conn.getresponse()
            return response.status, response.read().decode()
        finally:
            conn.close()

    def test_scoped_models_and_accounting_on_both_protocols(self):
        self.assertEqual(self.request("/v1/models")[0], 401)
        self.assertEqual(self.request("/admin/usage", self.alice)[0], 403)
        listed = json.loads(self.request("/v1/models", self.alice)[1])["data"]
        self.assertEqual([entry["id"] for entry in listed], ["one"])
        code, _ = self.request("/v1/chat/completions", self.alice,
                               {"model": "two", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 403)
        self.assertEqual(self.server.workers["two"].calls, [])
        code, reply = self.request("/v1/chat/completions", self.alice,
                                   {"model": "one", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(reply)["choices"][0]["message"]["content"], "hello")
        code, reply = self.request("/v1/responses", self.bob, {"model": "two", "input": "hi", "stream": True})
        self.assertEqual(code, 200)
        self.assertIn("response.completed", reply)
        self.assertEqual(self.server.workers["one"].calls[0]["principal"], "alice")
        self.assertEqual(self.server.workers["two"].calls[0]["principal"], "bob")
        report = json.loads(self.request("/admin/usage", self.admin)[1])["data"]
        self.assertEqual([(p["principal"], p["status"], p["completion_tokens"]) for p in report],
                         [("alice", "ok", 1), ("alice", "denied", None), ("bob", "ok", 1)])
        self.state.revoke("bob")
        self.assertEqual(self.request("/v1/models", self.bob)[0], 401)


class GatewayProxyTest(GatewayTest):
    public_origin = "https://models.example"

    def test_external_origin_and_forwarded_headers(self):
        self.assertEqual(self.request("/v1/models", self.alice)[0], 403)
        self.assertEqual(self.request("/v1/models", self.alice, Host="models.example",
                                      Origin="https://example.org")[0], 403)
        self.assertEqual(self.request("/v1/models", self.alice, Host="models.example",
                                      Origin="https://models.example", **{"X-Forwarded-For": "bad"})[0], 200)

    def test_scoped_models_and_accounting_on_both_protocols(self):
        original = self.request
        self.request = lambda *args, **kwargs: original(*args, Host="models.example", **kwargs)
        super().test_scoped_models_and_accounting_on_both_protocols()


class GatewayDecisionTest(GatewayTest):
    def test_decision_authorization_and_zero_output_tokens(self):
        body = {"model": "two", "state": "test", "questions": {"fixture": {"type": "noul", "instructions": "Test?"}}}
        self.assertEqual(self.request("/v1/systemone", self.alice, body)[0], 403)
        self.assertEqual(self.server.workers["two"].calls, [])
        status, reply = self.request("/v1/systemone", self.bob, body)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(reply)["answers"]["fixture"]["noul"], .9)
        self.assertEqual(self.server.workers["two"].calls[0]["principal"], "bob")
        self.assertEqual(self.state.report()[-1]["completion_tokens"], 0)
