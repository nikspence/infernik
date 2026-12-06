import base64
import unittest

from infernik.runtime import InferenceError
from infernik.systemone import request, validate_answers


QUESTIONS = {"color": {"type": "choice", "instructions": "What color?", "criteria": {"red": None, "blue": None}}}
IMAGE = base64.b64encode(b"\x89PNG\r\n\x1a\nfixture").decode()


class SystemOneTest(unittest.TestCase):
    def test_agentnik_base64_is_normalized(self):
        data = request({"model": "jev", "state": "Classify", "questions": QUESTIONS, "images": [IMAGE]}, vision=True)
        self.assertEqual(data["images"], ["data:image/png;base64," + IMAGE])
        self.assertEqual(data["questions"], QUESTIONS)

    def test_invalid_inputs_and_remote_images(self):
        for extra in ({"images": ["https://example.com/test.png"]}, {"stream": True}, {"questions": {}},
                      {"state": [{"role": "user", "content": [{"type": "image_url",
                                                               "image_url": {"url": "file:///tmp/image.png"}}]}]}):
            with self.subTest(extra=extra), self.assertRaises(InferenceError):
                request(dict({"state": "test", "questions": QUESTIONS}, **extra), vision=True)
        with self.assertRaisesRegex(InferenceError, "vision deployment"):
            request({"state": "test", "questions": QUESTIONS, "images": [IMAGE]}, vision=False)

    def test_probabilities_preserved_and_missing_usage_stays_unknown(self):
        answer = {"answers": {"color": {"type": "choice", "choice": "red",
                                       "confidence": .8, "probabilities": {"red": .9, "blue": .1}}}}
        result = validate_answers(answer, QUESTIONS)
        self.assertEqual(result.payload, answer)
        self.assertEqual(result.tokens, (None, None))
        answer["answers"]["color"]["probabilities"]["red"] = float("nan")
        with self.assertRaises(InferenceError):
            validate_answers(answer, QUESTIONS)
