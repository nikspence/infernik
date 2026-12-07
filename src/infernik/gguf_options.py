"""Typed model-level settings for llama-server, with no raw argument injection."""
import json
import math

LIMITS = {"context": (256, 1_048_576), "gpu_layers": (0, 100_000),
          "threads": (1, 256), "draft_max": (1, 64)}
CHOICES = {"flash_attention": {"auto", "on", "off"}, "speculative": {"none", "dspark", "mtp"}}
SAMPLING = {"temperature": (0, 2), "top_p": (0, 1), "min_p": (0, 1), "repeat_penalty": (0, 10)}
INTEGER_SAMPLING = {"top_k": (0, 1_000_000), "seed": (-1, 2**31 - 1)}
FIELDS = set(LIMITS) | set(CHOICES)


def options(values):
    if not isinstance(values, dict):
        raise ValueError("GGUF options must be an object.")
    normalized = {}
    for key, value in values.items():
        if key in LIMITS:
            minimum, maximum = LIMITS[key]
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{key} must be an integer from {minimum} to {maximum}.")
        elif key in SAMPLING or key in INTEGER_SAMPLING:
            low, high = (SAMPLING | INTEGER_SAMPLING)[key]
            types = (int,) if key in INTEGER_SAMPLING else (int, float)
            if type(value) not in types or not low <= value <= high or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number from {low} to {high}.")
        elif key == "stop":
            if (not isinstance(value, list) or not 1 <= len(value) <= 32
                    or any(not isinstance(s, str) or not 1 <= len(s) <= 1024 for s in value)):
                raise ValueError("Use up to 32 nonempty stop strings, each at most 1024 characters.")
        elif key not in CHOICES or not isinstance(value, str) or value not in CHOICES[key]:
            raise ValueError(f"Unknown GGUF option or value: {key}.")
        normalized[key] = value
    if normalized.get("draft_max") and normalized.get("speculative", "none") == "none":
        raise ValueError("Set a speculative mode before configuring draft length.")
    if normalized.get("speculative") == "dspark" and normalized.get("flash_attention", "on") != "on":
        raise ValueError("DSpark requires Flash Attention on.")
    return normalized


def encode(values):
    return json.dumps(options(values), sort_keys=True, separators=(",", ":")) if values else ""


def decode(value):
    return options(json.loads(value)) if value else {}
