from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import sqlite3
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from infernik.store import ModelSpec, Store, StoreError


class StorageTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "config.json").write_text("{}")
        (self.source / "model.safetensors").write_bytes(b"fixture")
        (self.source / "model.bin").write_bytes(b"not imported")
        self.store = Store(self.root / "state")
        self.spec = ModelSpec("demo", "hf", "org/demo", "sha")

    def test_list_columns_and_json(self):
        from infernik.cli import main

        def listing(*options):
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(main(["--home", str(self.store.home), "list", *options]), 0)
            return output.getvalue()

        self.assertEqual(listing().strip(), "No models installed.")
        self.store.install(self.spec, self.source)
        self.store.register("long-model-name", self.source)
        header, short, long = listing().splitlines()
        self.assertEqual(header.split(), ["NAME", "TASK", "BACKEND", "PLACEMENT", "PATH"])
        for line, alias in ((short, "demo"), (long, "long-model-name")):
            self.assertNotIn("\t", line)
            self.assertEqual(line.index("text"), header.index("TASK"))
            self.assertEqual(line[header.index("PATH"):], str(self.store.get(alias).path))
        self.assertEqual([item["alias"] for item in json.loads(listing("--json"))], ["demo", "long-model-name"])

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

    def test_reference_does_not_copy_move_or_delete_weights(self):
        item = self.store.register("portable-model", self.source, "vision")
        self.assertEqual((item.path, item.placement, item.spec.task), (self.source, "reference", "vision"))
        self.assertEqual(item.manifest, {})
        self.assertFalse(self.store.default_root().exists())
        self.assertEqual(Store(self.store.home).get("portable-model"), item)
        with self.assertRaisesRegex(StoreError, "does not move"):
            self.store.move("portable-model", self.root / "elsewhere")
        self.store.unregister("portable-model")
        self.assertEqual(self.store.list(), [])
        self.assertEqual((self.source / "model.safetensors").read_bytes(), b"fixture")

    def test_reference_cannot_point_at_an_infernik_managed_model(self):
        item = self.store.install(self.spec, self.source)
        with self.assertRaisesRegex(StoreError, "overlaps"):
            self.store.register("other", item.path)
        with self.assertRaisesRegex(StoreError, "only removes"):
            self.store.unregister(item.spec.alias)

    def test_incomplete_sharded_snapshot_is_rejected(self):
        index = self.source / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"layer": "model-00001-of-00002.safetensors"}}))
        with self.assertRaisesRegex(StoreError, "missing a safetensors shard"):
            self.store.register("incomplete", self.source)
        self.assertEqual(self.store.list(), [])

    def test_catalog_and_config_are_distinct_toml_files(self):
        model = self.store.install(self.spec, self.source)
        self.store.configure({"device": "cpu", "log_conversations": True})
        with (self.store.home / "models.toml").open("rb") as source:
            catalog = tomllib.load(source)
        self.assertEqual(catalog["models"]["demo"]["path"], str(model.path))
        with (self.store.home / "infernik.toml").open("rb") as source:
            config = tomllib.load(source)
        self.assertEqual(config["device"], "cpu")
        self.assertTrue(config["log_conversations"])
        self.assertNotIn("models", config)

    def test_alpha_registry_migrates_without_copying_weights(self):
        home = self.root / "alpha"
        home.mkdir()
        legacy = home / "registry.sqlite3"
        with sqlite3.connect(legacy) as db:
            db.execute("CREATE TABLE models (alias TEXT, spec TEXT, path TEXT, manifest TEXT, placement TEXT)")
            db.execute("CREATE TABLE settings (key TEXT, value TEXT)")
            db.execute("INSERT INTO settings VALUES ('model_root', ?)", (str(self.root / "default"),))
            db.execute("INSERT INTO models VALUES (?, ?, ?, ?, ?)",
                       ("demo", json.dumps(self.spec.__dict__), str(self.source), "{}", "override"))
        db.close()
        store = Store(home)
        self.assertEqual(store.default_root(), self.root / "default")
        self.assertEqual(store.get("demo").path, self.source)
        self.assertTrue((home / "registry.pre-toml.sqlite3").exists())
        self.assertEqual(Store(home).get("demo"), store.get("demo"))
