from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from infernik.decision_profiles import check, decode_profile
from infernik.store import Store
from infernik.systemone import DecisionUnavailable
from infernik.torch_decisions import TorchDecisions, format_answer, options_for


PROFILE = r"""
name = "numeric"
prompt = "$state\n$question\n${options}Answer:"
noul_order = ["false", "true"]
[labels]
choice = [{text = "[1]", token = "1"}, {text = "[2]", token = "2"}]
noul = ["N", "Y"]
score = ["0", "1", "2"]
[temperatures]
choice = 0.5
"""


class DecisionProfileTests(unittest.TestCase):
    def test_custom_token_ids_and_temperature_reach_the_forward_readout(self):
        captured = {}

        class Inputs(dict):
            input_ids = SimpleNamespace(shape=(1, 20))

            def to(self, device):
                return self

        class Tokenizer:
            all_special_ids = []

            def encode(self, label, **kwargs):
                return [{"1": 10, "2": 25}[label]]

            def __call__(self, **kwargs):
                captured["prompt"] = kwargs["text"][0]
                return Inputs()

        class Logits:
            def __getitem__(self, key):
                captured["positions"] = key
                return self

            def float(self):
                return self

            def __truediv__(self, temperature):
                captured["temperature"] = temperature
                return self

            def softmax(self, dim):
                return self

            def tolist(self):
                return [.2, .8]

        class Model:
            def forward(self, *, logits_to_keep, use_cache):
                captured["forward"] = logits_to_keep, use_cache
                return SimpleNamespace(logits=Logits())

            __call__ = forward

            def get_input_embeddings(self):
                return SimpleNamespace(weight=SimpleNamespace(device="cpu"))

        profile = check({
            "name": "numeric", "prompt": "$state $question $options",
            "labels": {"choice": [{"text": "[1]", "token": "1"}, {"text": "[2]", "token": "2"}]},
            "temperatures": {"choice": 0.5},
        })
        worker = SimpleNamespace(vision=False, processor=Tokenizer(), model=Model(),
                                 torch=SimpleNamespace(inference_mode=nullcontext))
        result = TorchDecisions(worker, profile).decide({
            "model": "numeric", "state": "Paint", "questions": {
                "color": {"type": "choice", "instructions": "Which?", "criteria": {"red": None, "blue": None}},
            },
        })
        self.assertIn("[2]. blue", captured["prompt"])
        self.assertEqual(captured["positions"], (0, -1, [10, 25]))
        self.assertEqual(captured["forward"], (1, False))
        self.assertEqual(captured["temperature"], .5)
        self.assertEqual(result.payload["answers"]["color"]["choice"], "blue")
        self.assertEqual(result.tokens, (20, 0))

    def test_custom_profile_survives_removing_its_source_file(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            profile = root / "profile.toml"
            profile.write_text(PROFILE, encoding="utf-8")
            snapshot = root / "checkpoint"
            snapshot.mkdir()
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
            (snapshot / "model.safetensors").touch()
            store = Store(root / "home")
            store.register("model", snapshot)
            store.set_decision_profile("model", profile)
            profile.unlink()
            result = decode_profile(Store(store.home).get("model").spec.decision_profile)
            self.assertEqual((result.labels["choice"][0].text, result.labels["choice"][0].token), ("[1]", "1"))
            self.assertEqual(result.temperatures["choice"], 0.5)
            self.assertEqual(format_answer("noul", options_for("noul", {}, result), [.25, .75])["noul"], .75)
            store.set_decision_profile("model", None)
            self.assertFalse(store.get("model").spec.decision_profile)

    def test_labels_must_each_be_one_ordinary_token(self):
        profile = check({"name": "custom", "prompt": "$state $question $options",
                         "labels": {"choice": ["abc", "x"]}})
        tokenizer = SimpleNamespace(all_special_ids=[0], encode=lambda label, **_: list(map(ord, label)))
        worker = SimpleNamespace(vision=False, processor=tokenizer)
        with self.assertRaisesRegex(DecisionUnavailable, "one ordinary token"):
            TorchDecisions(worker, profile)

    def test_scoring_maps_back_to_client_keys(self):
        answer = format_answer("choice", [("a-key", None), ("b-key", "Description")], [.125, .875])
        self.assertEqual(answer["choice"], "b-key")
        self.assertEqual(answer["confidence"], .75)
        score = format_answer("score", [("0", "Low"), ("1", "Medium"), ("2", "High")], [.1, .2, .7])
        self.assertAlmostEqual(score["score"], 1.6)
        self.assertEqual(score["legend"]["2"], "High")
