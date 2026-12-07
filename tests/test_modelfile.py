from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from infernik.modelfile import inspect
from infernik.model_management import apply
from infernik.store import Store, StoreError
from test_gguf import fixture


class ModelfileTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        self.path = self.source / "Modelfile"
        self.store = Store(self.root / "home")

    def write(self, text):
        self.path.write_text(text, encoding="utf-8")

    def test_ollama_export_sidecars_and_review(self):
        for alias, architecture in [("d1", "lfm2"), ("clef", "clef")]:
            with self.subTest(alias=alias):
                base = fixture(self.source / f"{alias}_1.gguf", **{"general.architecture": architecture})
                sidecar = fixture(self.source / f"{alias}_2.gguf", **{"general.architecture": "clip"})
                self.write(f'# ollama show\nFROM ./{base.name}\nFROM ./{sidecar.name}\n'
                           'TEMPLATE {{ .Prompt }}\nPARAMETER num_ctx 16384\n')
                preview = inspect(self.path, alias)
                self.assertEqual(preview["task"], "vision")
                self.assertEqual(preview["gguf_options"], {"context": 16384})
                self.assertEqual(set(preview["files"]), {str(base), str(sidecar)})
                with self.assertRaisesRegex(StoreError, "unsupported"):
                    apply(self.store, "register-modelfile", alias=alias, source=self.path, review=preview["review"])
                apply(self.store, "register-modelfile", alias=alias, source=self.path,
                      review=preview["review"], confirmed=True)
                self.assertEqual(self.store.get(alias).spec.projector, sidecar.name)

    def test_single_file_and_sampling_with_unsupported_multiline_template(self):
        weight = fixture(self.source / "model file.gguf")
        self.write('FROM "./model file.gguf"\nTEMPLATE """\nFROM not-a-file\n"""\n'
                   'PARAMETER temperature 0.7\nPARAMETER top_k 20\nPARAMETER stop "done!"\n'
                   'PARAMETER stop "END"\n')
        preview = inspect(self.path, "model")
        self.assertEqual(preview["source"], str(weight))
        self.assertEqual(preview["gguf_options"], {"temperature": .7, "top_k": 20, "stop": ["done!", "END"]})
        self.assertEqual(len(preview["warnings"]), 1)
        apply(self.store, "import-modelfile", alias="model", source=self.path,
              review=preview["review"], confirmed=True)
        self.assertEqual(set(self.store.get("model").manifest), {weight.name})
        self.path.write_text(self.path.read_text() + "PARAMETER num_ctx 1024\n", encoding="utf-8")
        with self.assertRaisesRegex(StoreError, "Preview it again"):
            apply(self.store, "import-modelfile", alias="model", source=self.path,
                  review=preview["review"], confirmed=True)

    def test_safetensors_directory_ignores_runtime_specific_parameters(self):
        directory = self.source / "snapshot"
        directory.mkdir()
        (directory / "config.json").write_text("{}")
        (directory / "model.safetensors").touch()
        self.write("FROM ./snapshot\nPARAMETER num_ctx 4096\n")
        preview = inspect(self.path, "local")
        self.assertEqual(preview["backend"], "transformers")
        self.assertFalse(preview["gguf_options"])
        self.assertIn("not applied to Transformers", preview["warnings"][0])

    def test_dspark_from_metadata_and_ambiguous_models(self):
        fixture(self.source / "base.gguf")
        fixture(self.source / "draft.gguf", **{"general.architecture": "dflash",
                                                "dflash.has_confidence_head": 0})
        self.write("FROM ./base.gguf\nFROM ./draft.gguf\n")
        self.assertEqual(inspect(self.path, "draft")["gguf_options"], {"speculative": "dspark"})
        fixture(self.source / "other.gguf")
        self.write("FROM ./base.gguf\nFROM ./other.gguf\n")
        with self.assertRaisesRegex(StoreError, "more than one"):
            inspect(self.path, "ambiguous")
