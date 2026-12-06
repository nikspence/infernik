from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from infernik.gguf import GGUFError
from infernik.store import Store, local_model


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
