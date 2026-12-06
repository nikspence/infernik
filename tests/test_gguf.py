from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest

from infernik.gguf import GGUFError
from infernik.llama_worker import END, completion_events, device_args
from infernik.runtime import InferenceError
from infernik.store import Store, local_model
from infernik.tool_calls import ToolError, request_tools


def fixture(path, **values):
    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    tags = {"general.architecture": "qwen3", **values}
    fields = b""
    for key, value in tags.items():
        fields += string(key)
        fields += (struct.pack("<II", 4, value) if isinstance(value, int)
                   else struct.pack("<I", 8) + string(value))
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, len(tags)) + fields)
    return path


class GGUFTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        self.store = Store(self.root / "state")

    def test_in_place_registration_and_sidecar(self):
        weights = fixture(self.source / "weights.gguf")
        projector = fixture(self.source / "mmproj.gguf", **{"general.type": "mmproj"})
        registered = self.store.register("vision", weights, projector=projector)
        self.assertEqual((registered.spec.backend, registered.spec.task, registered.spec.projector),
                         ("gguf", "vision", projector.name))
        self.assertEqual(self.store.get("vision"), registered)
        self.assertFalse(self.store.default_root().exists())
        self.store.unregister("vision")
        self.assertTrue(weights.exists() and projector.exists())

    def test_copy_and_move_only_the_selected_shards_and_projector(self):
        first = fixture(self.source / "base-00001-of-00002.gguf", **{"split.count": 2, "split.no": 0})
        second = fixture(self.source / "base-00002-of-00002.gguf", **{"split.count": 2, "split.no": 1})
        projector = fixture(self.source / "sidecar.gguf", **{"general.type": "mmproj"})
        unrelated = fixture(self.source / "other.gguf")
        spec, path = local_model("vision", first, projector=projector)
        item = self.store.install(spec, path)
        self.assertEqual(set(item.manifest), {first.name, second.name, projector.name})
        moved, leftover = self.store.move("vision", self.root / "new")
        self.assertIsNone(leftover)
        self.assertEqual(moved.manifest, item.manifest)
        self.assertTrue(unrelated.exists() and first.exists())

    def test_missing_shard_and_wrong_artifact_fail(self):
        first = fixture(self.source / "base-00001-of-00002.gguf", **{"split.count": 2, "split.no": 0})
        with self.assertRaisesRegex(GGUFError, "Missing GGUF shard"):
            self.store.register("missing", first)
        projector = fixture(self.source / "mmproj.gguf", **{"general.type": "mmproj"})
        with self.assertRaisesRegex(GGUFError, "model file is a projector"):
            self.store.register("projector", projector)


class LlamaStreamTest(unittest.TestCase):
    def test_translates_text_usage_and_terminal_status(self):
        stream = [
            {"choices": [{"delta": {"reasoning_content": "private scratchpad"}}]},
            {"choices": [{"delta": {"content": "hello"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 3}},
            END,
        ]
        text, result = completion_events(stream, None, perf_counter())
        self.assertEqual(text, "hello")
        self.assertEqual((result.prompt_tokens, result.completion_tokens, result.finish_reason), (4, 3, "stop"))

    def test_validates_complete_native_calls_before_yielding(self):
        request = request_tools({"tools": [{"type": "function", "function": {"name": "lookup"}}]})
        events = [{"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "lookup",
                                                                                  "arguments": "{"}}]}}]},
                  {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]}}]},
                  {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}, END]
        call, result = completion_events(events, request, perf_counter())
        self.assertEqual((call.name, call.arguments, result.finish_reason), ("lookup", "{}", "tool_calls"))
        self.assertIsNone(result.completion_tokens)
        with self.assertRaises(ToolError):
            list(completion_events(events[:1] + events[2:], request, perf_counter()))
        with self.assertRaises(InferenceError):
            list(completion_events(events[:-1], request, perf_counter()))

    def test_only_explicit_gpu_devices_are_passed(self):
        self.assertIn("CUDA0,CUDA1", device_args("cuda", 2))
        self.assertIn("none", device_args("cpu", None))

    def test_guard_stops_child_when_owner_pipe_closes(self):
        with TemporaryDirectory() as temp:
            log = Path(temp) / "backend.log"
            with subprocess.Popen([sys.executable, "-m", "infernik.gguf_guard", str(log),
                                   sys.executable, "-c", "import time; time.sleep(45)"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as guard:
                out, errors = guard.communicate(timeout=12)
                self.assertEqual(guard.returncode, 0, errors.decode(errors="replace"))
                self.assertTrue(out.strip().isdigit(), out)
