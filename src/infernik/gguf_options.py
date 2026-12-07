"""Typed model-level settings for llama-server, with no raw argument injection."""
import json

LIMITS = {"context": (256, 1_048_576), "gpu_layers": (0, 100_000),
          "threads": (1, 256), "draft_max": (1, 64)}
CHOICES = {"flash_attention": {"auto", "on", "off"}, "speculative": {"none", "dspark", "mtp"}}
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
