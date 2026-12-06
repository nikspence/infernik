"""System One validation and image compatibility at the API boundary."""
import base64
import binascii
from dataclasses import dataclass
import math

from .runtime import IMAGE, InferenceError


class DecisionUnavailable(InferenceError):
    pass


@dataclass(frozen=True)
class DecisionResult:
    payload: dict

    @property
    def tokens(self):
        usage = self.payload.get("usage")
        if not isinstance(usage, dict):
            return None, None
        return tuple(v if type(v) is int and v >= 0 else None
                     for v in (usage.get("input_tokens"), usage.get("output_tokens")))


def image_url(value):
    if not isinstance(value, str) or len(value) > 8_400_040:
        raise InferenceError("Use PNG, JPEG, or WebP images of up to 6 MiB.")
    match = IMAGE.fullmatch(value)
    payload = match[2] if match else value
    try:
        decoded = base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise InferenceError("System One images must be inline data URLs or base64, not remote URLs.") from exc
    kind = ("png" if decoded.startswith(b"\x89PNG\r\n\x1a\n") else
            "jpeg" if decoded.startswith(b"\xff\xd8\xff") else
            "webp" if decoded[:4] == b"RIFF" and decoded[8:12] == b"WEBP" else None)
    if not kind or len(decoded) > 6 * 1024 * 1024 or (match and match[1] != kind):
        raise InferenceError("System One image data must match PNG, JPEG, or WebP format.")
    return f"data:image/{kind};base64,{payload}"


def request(body, *, vision):
    if set(body) - {"model", "state", "questions", "images", "files", "stream"}:
        raise InferenceError("Unsupported System One request fields.")
    if body.get("stream", False) is not False:
        raise InferenceError("System One does not support streaming.")
    if "state" not in body or not isinstance(body["state"], (str, list, dict, type(None))):
        raise InferenceError("System One state must be text, a JSON object or array, or null.")
    questions = body.get("questions")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= 32:
        raise InferenceError("Send 1–32 named System One questions.")
    for name, question in questions.items():
        if not isinstance(name, str) or not name.strip() or len(name) > 128 or not isinstance(question, dict):
            raise InferenceError("Invalid System One question.")
        if set(question) - {"type", "instructions", "criteria"}:
            raise InferenceError("Unsupported System One question fields.")
        kind = question.get("type")
        if kind not in ("choice", "score", "noul"):
            raise InferenceError("System One question type must be choice, score, or noul.")
        criteria = question.get("criteria")
        if kind == "choice" and (not isinstance(criteria, dict) or not 2 <= len(criteria) <= 255):
            raise InferenceError("Choice questions need an object with 2–255 options.")
        if kind == "score" and (not isinstance(criteria, list) or not 2 <= len(criteria) <= 10):
            raise InferenceError("Score questions need 2–10 ordered levels.")
        if kind == "noul" and criteria is not None and (
            not isinstance(criteria, dict) or set(criteria) != {"true", "false"}
        ):
            raise InferenceError("Noul criteria must have true and false descriptions when supplied.")
    normalized = {key: body[key] for key in ("model", "state", "questions") if key in body}
    images = []
    for key in ("images", "files"):
        if key in body:
            if not isinstance(body[key], list):
                raise InferenceError("System One images and files must be arrays.")
            images.extend(body[key])
    if images:
        if not vision or len(images) > 4:
            raise InferenceError("Use a vision deployment and at most four System One image attachments.")
        normalized["images"] = [image_url(value) for value in images]
    state = body["state"]
    messages = state.get("messages") if isinstance(state, dict) else state
    if isinstance(messages, list):
        found = 0
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get("content"), list):
                continue
            for part in message["content"]:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "input_audio":
                    raise InferenceError("System One audio is not supported in this release.")
                if part.get("type") == "image_url":
                    value = part.get("image_url")
                    url = value.get("url") if isinstance(value, dict) else None
                    found += 1
                    if not vision or found + len(images) > 4 or not isinstance(url, str) or not url.startswith("data:"):
                        raise InferenceError("Use a vision deployment and up to four inline image data URLs.")
                    image_url(url)
    return normalized


def validate_answers(payload, questions):
    answers = payload.get("answers") if isinstance(payload, dict) else None
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise InferenceError("The decision backend did not return one answer per question.")

    def probability(value):
        return type(value) in (int, float) and 0 <= value <= 1

    for name, answer in answers.items():
        kind = questions[name]["type"]
        if not isinstance(answer, dict) or answer.get("type") != kind:
            raise InferenceError("The decision backend returned the wrong answer type.")
        if kind == "noul":
            if not probability(answer.get("noul")):
                raise InferenceError("Decision backend returned an invalid noul probability.")
            continue
        values = answer.get("probabilities")
        keys = (set(questions[name]["criteria"]) if kind == "choice"
                else {str(i) for i in range(len(questions[name]["criteria"]))})
        if not isinstance(values, dict) or set(values) != keys or not all(map(probability, values.values())):
            raise InferenceError("The decision backend returned invalid option probabilities.")
        if not math.isclose(sum(values.values()), 1, abs_tol=1e-4):
            raise InferenceError("Decision backend probabilities did not sum to one.")
        if not probability(answer.get("confidence")):
            raise InferenceError("Decision backend returned invalid confidence.")
        if kind == "choice" and (not isinstance(answer.get("choice"), str) or answer["choice"] not in keys):
            raise InferenceError("Decision backend selected an unknown option.")
        if kind == "score" and (type(answer.get("score")) not in (int, float)
                                or not 0 <= answer["score"] <= len(keys)-1):
            raise InferenceError("Decision backend returned an invalid score.")
    return DecisionResult(payload)
