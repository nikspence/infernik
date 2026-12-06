from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from infernik.server_state import ServerState
from infernik.store import StoreError


class ServerStateTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.state = ServerState(root / "server")
        model = root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        (model / "model.safetensors").touch()
        self.state.store.register("demo", model)

    def test_permissions_rotation_and_revocation(self):
        key = self.state.issue("alice")
        principal = self.state.authenticate("Bearer " + key)
        self.assertEqual(self.state.allowed(principal), set())
        self.state.grant("alice", "demo")
        self.assertEqual(self.state.allowed(principal), {"demo"})
        new = self.state.issue("alice", rotate=True)
        self.assertIsNone(self.state.authenticate("Bearer " + key))
        self.assertEqual(self.state.authenticate("Bearer " + new), principal)
        self.state.revoke("alice")
        self.assertIsNone(self.state.authenticate("Bearer " + new))
        self.assertNotIn(key.encode(), (self.state.home / "server.sqlite3").read_bytes())
        self.assertEqual(len(self.state.audit()), 4)

    def test_deployments_and_usage_missing_counts(self):
        with self.assertRaises(StoreError):
            self.state.deploy("demo", "cuda:0,0", 1)
        self.state.deploy("demo", "cpu", 2)
        self.assertEqual(self.state.deployments()[0].threads, 2)
        self.state.begin("r1", "alice", "demo", "/v1/responses", "denied")
        self.state.begin("r2", "bob", "demo", "/v1/responses", "running", "rev")
        self.state.finish("r2", "ok", 5, 3, 7)
        self.assertIsNone(self.state.report()[0]["prompt_tokens"])
        self.assertEqual(self.state.report()[1]["completion_tokens"], 7)

    def test_gateway_lock_excludes_another_owner(self):
        other = ServerState(self.state.home)
        with self.state.gateway_lock():
            with self.assertRaisesRegex(StoreError, "already running"), other.gateway_lock():
                pass
        with other.gateway_lock():
            pass
