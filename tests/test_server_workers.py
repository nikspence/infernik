from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest

from infernik.runtime import Result
from infernik.server_state import Deployment
from infernik.server_workers import PrivateWorker, WorkerBusy


def fake_worker(channel, cancel, home, deployment, policy):
    try:
        channel.send(("ready", {"tool_calling": True, "revision": "fixture"}))
        while True:
            message = channel.recv()
            if message is None:
                return
            channel.send(("event", deployment.model + ":" + message["principal"]))
            if message.get("wait"):
                cancel.wait(3)
            if not cancel.is_set():
                channel.send(("event", Result(2, 1, 1, 2, "stop")))
            channel.send(("done", None))
    finally:
        channel.close()


class ServerWorkersTest(unittest.TestCase):
    def test_independent_worker_capacity_and_cancellation(self):
        with TemporaryDirectory() as temp:
            first = PrivateWorker(Path(temp), Deployment("first", "cpu", 1), None, target=fake_worker)
            self.addCleanup(first.close)
            second = PrivateWorker(Path(temp), Deployment("second", "cpu", 1), None, target=fake_worker)
            self.addCleanup(second.close)
            deadline = monotonic() + 15
            while (first.snapshot()["status"] != "ready" or second.snapshot()["status"] != "ready") and monotonic() < deadline:
                sleep(.05)
            active = first.stream(principal="alice", wait=True)
            self.assertEqual(next(active), "first:alice")
            with self.assertRaises(WorkerBusy):
                next(first.stream(principal="alice"))
            self.assertEqual(list(second.stream(principal="bob"))[0], "second:bob")
            active.close()
            self.assertEqual(list(first.stream(principal="alice"))[0], "first:alice")
