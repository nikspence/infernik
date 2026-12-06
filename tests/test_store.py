from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from infernik.store import ModelSpec, Store, StoreError


class StorageTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "config.json").write_text("{}")
        (self.source / "model.safetensors").write_bytes(b"fixture")
        (self.source / "model.bin").write_bytes(b"not imported")
        self.store = Store(self.root / "state")
        self.spec = ModelSpec("demo", "hf", "org/demo", "sha")

    def test_move_does_not_move_other_models_or_source(self):
        first = self.store.install(self.spec, self.source)
        second = self.store.install(ModelSpec("other", "hf", "org/demo", "sha"), self.source,
                                    self.root / "override")
        self.store.set_default(self.root / "new-default")
        self.assertEqual(self.store.get("demo").path, first.path)
        moved, leftover = self.store.move("demo", self.store.default_root(), placement="default")
        self.assertIsNone(leftover)
        self.assertFalse(first.path.exists())
        self.assertFalse((moved.path / "model.bin").exists())
        self.assertTrue((self.source / "model.bin").exists())
        self.assertEqual(Store(self.store.home).get("demo"), moved)
        self.assertEqual(self.store.get("other"), second)

    def test_failed_switch_keeps_original(self):
        first = self.store.install(self.spec, self.source)
        target = self.root / "new"
        with patch.object(self.store, "_save", side_effect=RuntimeError("failed registry write")):
            with self.assertRaisesRegex(RuntimeError, "registry write"):
                self.store.move("demo", target)
        self.assertEqual(self.store.get("demo"), first)
        self.assertTrue(first.path.is_dir())
        self.assertEqual(list(target.iterdir()), [])

    def test_running_worker_blocks_move(self):
        self.store.install(self.spec, self.source)
        with self.store.lease("demo"), self.assertRaisesRegex(StoreError, "busy"):
            Store(self.store.home).move("demo", self.root / "new")

    def test_modified_snapshot_cannot_move(self):
        item = self.store.install(self.spec, self.source)
        (item.path / "model.safetensors").write_bytes(b"corrupted")
        with self.assertRaisesRegex(StoreError, "modified"):
            self.store.move("demo", self.root / "new")
