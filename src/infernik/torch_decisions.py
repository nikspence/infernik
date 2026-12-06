"""Native final-position logits for explicitly configured decision models."""
import base64
from io import BytesIO
import inspect
import json
import math
from string import Template

from .runtime import InferenceError
from .systemone import DecisionUnavailable, validate_answers


def plain(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)


def collect_inputs(body):
    images = list(body.get("images", ()))
    state = body["state"]
    messages = state.get("messages") if isinstance(state, dict) else state
    if not isinstance(messages, list):
        return state, images
    clean = []
    changed = False
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            clean.append(message)
            continue
        parts = []
        for part in message["content"]:
            if isinstance(part, dict) and part.get("type") == "image_url":
                images.append(part["image_url"]["url"])
                changed = True
            else:
                parts.append(part)
        clean.append(dict(message, content=parts))
    if changed:
        state = dict(state, messages=clean) if isinstance(state, dict) else clean
    return state, images


def options_for(kind, question, profile):
    criteria = question.get("criteria")
    if kind == "choice":
        return list(criteria.items())
    if kind == "score":
        return [(str(index), description) for index, description in enumerate(criteria)]
    descriptions = criteria or {"true": "The statement is true.", "false": "The statement is false."}
    return [(key, descriptions[key]) for key in profile.noul_order]


def format_answer(kind, options, probabilities):
    best = max(range(len(options)), key=probabilities.__getitem__)
    values = {key: value for (key, _), value in zip(options, probabilities, strict=True)}
    if kind == "noul":
        return {"type": kind, "noul": values["true"]}
    count = len(options)
    if kind == "choice":
        uniform = 1 / count
        confidence = (probabilities[best] - uniform) / (1 - uniform)
        return {"type": kind, "choice": options[best][0], "probabilities": values,
                "confidence": max(0., min(1., confidence))}
    expected = sum(index * value for index, value in enumerate(probabilities))
    distance = sum(abs(index - best) * value for index, value in enumerate(probabilities))
    baseline = sum(abs(index - (count - 1) / 2) for index in range(count)) / count
    legend = {key: plain(description) for key, description in options}
    return {"type": kind, "score": min(count - 1, expected), "legend": legend, "probabilities": values,
            "confidence": max(0., min(1., 1 - distance / baseline))}


class TorchDecisions:
    def __init__(self, worker, profile):
        self.worker = worker
        self.profile = profile
        self.tokenizer = worker.processor.tokenizer if worker.vision else worker.processor
        self.ids = {}
        for kind, labels in profile.labels.items():
            ids = []
            for label in labels:
                token = self.tokenizer.encode(label.token, add_special_tokens=False)
                if len(token) != 1 or token[0] in self.tokenizer.all_special_ids:
                    raise DecisionUnavailable(f"Profile {profile.name} requires one ordinary token per {kind} label: {label.token!r}.")
                ids.append(token[0])
            if len(set(ids)) != len(ids):
                raise DecisionUnavailable(f"Profile {profile.name} maps multiple {kind} labels to one token.")
            self.ids[kind] = ids
        self.last_logits = "logits_to_keep" in inspect.signature(worker.model.forward).parameters

    def decide(self, body):
        state, urls = collect_inputs(body)
        images = []
        if urls and (not self.worker.vision or not self.profile.image_marker):
            raise DecisionUnavailable("This Transformers decision profile does not support images.")
        if urls:
            from PIL import Image
        for url in urls:
            try:
                raw = base64.b64decode(url.split(",", 1)[1], validate=True)
                with Image.open(BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as image:
                    if image.width * image.height > 16_000_000:
                        raise InferenceError("Images may contain up to 16 megapixels.")
                    images.append(image.convert("RGB"))
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                raise InferenceError("A decision image could not be decoded.") from exc
        answers, input_tokens = {}, 0
        torch = self.worker.torch
        for name, question in body["questions"].items():
            kind = question["type"]
            labels = self.profile.labels.get(kind)
            if not labels:
                raise DecisionUnavailable(f"Profile {self.profile.name} does not support {kind} questions.")
            options = options_for(kind, question, self.profile)
            if len(options) > len(labels):
                raise InferenceError(f"Profile {self.profile.name} supports at most {len(labels)} {kind} options.")
            lines = []
            for label, (key, value) in zip(labels, options):
                description = "" if value is None else plain(value)
                lines.append(Template(self.profile.option_template).substitute(
                    label=label.text, key=key, description=description,
                    description_suffix=f": {description}" if description else ""))
            prompt = Template(self.profile.prompt).substitute(
                state=plain(state), question=plain(question.get("instructions", "")), options="".join(lines),
                images=self.profile.image_marker * len(images), type=kind)
            kwargs = {"text": [prompt], "return_tensors": "pt", "padding": False}
            if images:
                kwargs["images"] = images
            inputs = self.worker.processor(**kwargs)
            length = inputs.input_ids.shape[-1]
            if length > self.profile.max_input_tokens:
                raise InferenceError("Decision input exceeds the profile's context limit.")
            device = self.worker.model.get_input_embeddings().weight.device
            inputs = inputs.to(device)
            extra = {"logits_to_keep": 1} if self.last_logits else {}
            with torch.inference_mode():
                outputs = self.worker.model(**inputs, use_cache=False, **extra)
                logits = outputs.logits[0, -1, self.ids[kind][:len(options)]].float()
                probabilities = (logits / self.profile.temperatures.get(kind, 1.)).softmax(dim=-1).tolist()
            if not all(math.isfinite(value) for value in probabilities):
                raise InferenceError("Decision model returned non-finite scores.")
            answers[name] = format_answer(kind, options, probabilities)
            input_tokens += length
        return validate_answers({"model": body["model"], "answers": answers,
                                 "usage": {"input_tokens": input_tokens, "output_tokens": 0}}, body["questions"])
