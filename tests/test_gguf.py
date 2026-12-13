from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest

from infernik.gguf import GGUFError
from infernik.llama_worker import END, check_speculative_support, completion_events, device_args, model_args, server_command
from infernik.runtime import InferenceError
from infernik.store import Store, local_model
from infernik.tool_calls import ToolError, request_tools


def fixture(path, tensors=1, **values):
    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    tags = {"general.architecture": "qwen3", **values}
    fields = b""
    for key, value in tags.items():
        if value is None:
            continue
        fields += string(key)
        fields += (struct.pack("<II", 4, value) if isinstance(value, int)
                   else struct.pack("<I", 8) + string(value))
    count = sum(value is not None for value in tags.values())
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, tensors, count) + fields)
    return path


class GGUFTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        self.store = Store(self.root / "state")

    def test_server_command(self):
        for name in ("llama", "LLAMA.EXE", "llama-server", "llama-server.exe"):
            binary = self.root / name
            expected = [str(binary)] + ([] if "server" in name else ["serve"])
            self.assertEqual(server_command(binary, {}), expected)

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

    def test_metadata_only_first_shard(self):
        split = {"split.count": 2, "split.tensors.count": 3}
        first = fixture(self.source / "base-00001-of-00002.gguf", tensors=0, **split, **{"split.no": 0})
        second = self.source / "base-00002-of-00002.gguf"
        tail = {**split, "split.no": 1, "general.architecture": None}
        fixture(second, tensors=3, **tail)
        self.store.register("split", first)
        fixture(second, tensors=2, **tail)
        with self.assertRaisesRegex(GGUFError, "tensor count"):
            self.store.register("short", first)
        fixture(second, tensors=3, **{**tail, "general.architecture": "other"})
        with self.assertRaisesRegex(GGUFError, "Unexpected GGUF shard"):
            self.store.register("mixed", first)
        for path in (fixture(second, tensors=0, **tail), fixture(self.source / "empty.gguf", tensors=0)):
            with self.assertRaisesRegex(GGUFError, "metadata counts"):
                self.store.register("empty", path)

    def test_missing_shard_and_wrong_artifact_fail(self):
        first = fixture(self.source / "base-00001-of-00002.gguf", **{"split.count": 2, "split.no": 0})
        with self.assertRaisesRegex(GGUFError, "Missing GGUF shard"):
            self.store.register("missing", first)
        projector = fixture(self.source / "mmproj.gguf", **{"general.type": "mmproj"})
        with self.assertRaisesRegex(GGUFError, "model file is a projector"):
            self.store.register("projector", projector)

    def test_draft_and_typed_settings_survive_move(self):
        base = fixture(self.source / "base.gguf")
        draft = fixture(self.source / "draft.gguf", **{"general.architecture": "dspark"})
        spec, root = local_model("spec", base, draft=draft,
                                 gguf_options={"speculative": "dspark", "context": 1024, "draft_max": 7})
        item = self.store.install(spec, root)
        self.assertIn(draft.name, item.manifest)
        moved, _ = self.store.move("spec", self.root / "destination")
        settings = self.store.configure_gguf("spec", {"gpu_layers": 3})
        self.assertEqual(settings["context"], 1024)
        args = model_args(moved.spec, moved.path, settings, "cuda", None)
        self.assertEqual(args[args.index("--model-draft") + 1], str(moved.path / draft.name))
        self.assertEqual(args[args.index("--gpu-layers") + 1], "3")
        self.assertIn("draft-dspark", args)
        with self.assertRaisesRegex(InferenceError, "does not advertise"):
            check_speculative_support("--spec-type draft-mtp", "dspark", args)
        check_speculative_support(" ".join(args), "dspark", args)
        with self.assertRaisesRegex(ValueError, "integer"):
            self.store.configure_gguf("spec", {"context": "1024"})

    def test_embedded_mtp_has_no_sidecar_argument(self):
        base = fixture(self.source / "base.gguf")
        conf = {"speculative": "mtp"}
        item = self.store.register("mtp", base, gguf_options=conf)
        args = model_args(item.spec, item.path, conf, "cpu", None)
        self.assertIn("draft-mtp", args)
        self.assertNotIn("--model-draft", args)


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
