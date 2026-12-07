"""Preview a conservative, local subset of Ollama Modelfiles without executing them."""
from hashlib import sha256
import json
from pathlib import Path

from .gguf import metadata
from .gguf_options import INTEGER_SAMPLING, SAMPLING, options
from .store import StoreError, local_model, validate_installation


MAX_BYTES = 65536
INTS = {"num_ctx": "context", "num_gpu": "gpu_layers", "num_thread": "threads",
        **{name: name for name in INTEGER_SAMPLING}}


def directives(text):
    lines = iter(enumerate(text.splitlines(), 1))
    for number, line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pieces = line.split(maxsplit=1)
        if len(pieces) != 2:
            raise StoreError(f"Modelfile line {number}: missing directive value.")
        name, value = pieces
        name = name.upper()
        position = 0 if value.startswith('"""') else -1
        if position < 0 and name == "PARAMETER":
            arg = value.split(maxsplit=1)
            if len(arg) == 2 and arg[1].startswith('"""'):
                position = value.index('"""')
        if position >= 0:
            if name == "FROM":
                raise StoreError(f"Modelfile line {number}: FROM must be a single-line path.")
            value = value[position + 3:]
            ending = value.find('"""')
            if ending < 0:
                for _, part in lines:
                    value += "\n" + part
                    ending = value.find('"""')
                    if ending >= 0:
                        break
            if ending < 0 or value[ending + 3:].strip():
                raise StoreError(f"Modelfile line {number}: invalid triple-quoted value.")
            prefix = (arg[0] + " ") if position > 0 else ""
            value = prefix + json.dumps(value[:ending])
        yield number, name, value


def unquote(value):
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1]
    if value.startswith('"'):
        if not value.endswith('"') or len(value) < 2:
            raise StoreError("Unterminated quoted Modelfile value.")
        try:
            decoded = json.loads(value)
        except ValueError:
            return value[1:-1]  # Quoted Windows paths need not use JSON escapes.
        if not isinstance(decoded, str):
            raise StoreError("Expected a quoted string.")
        return decoded
    return value


def inspect(path, alias):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise StoreError("Select a local Modelfile.")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise StoreError("Modelfile exceeds 64 KiB.")
    sources, warnings, mapped = [], [], {}
    for line, key, value in directives(raw.decode("utf-8-sig")):
        if key == "FROM":
            # Keep a literal Windows path even if it contains a JSON escape such as \t.
            if value.startswith(('"', "'")) and (len(value) < 2 or value[-1] != value[0]):
                raise StoreError(f"Modelfile line {line}: unterminated FROM path.")
            value = value[1:-1] if value.startswith(('"', "'")) else value
            try:
                source = (path.parent / Path(value).expanduser()).resolve(strict=True)
            except OSError as exc:
                raise StoreError(f"Modelfile line {line}: FROM must refer to an existing local path, not an Ollama tag.") from exc
            if source not in sources:
                sources.append(source)
            if len(sources) > 32:
                raise StoreError("A Modelfile may name at most 32 local artifacts.")
        elif key == "PARAMETER":
            pair = value.split(maxsplit=1)
            if len(pair) != 2:
                raise StoreError(f"Modelfile line {line}: expected a parameter and value.")
            name, argument = pair
            name = name.lower()
            try:
                if name in INTS:
                    mapped[INTS[name]] = int(argument)
                elif name in SAMPLING:
                    mapped[name] = float(argument)
                elif name == "stop":
                    mapped.setdefault("stop", []).append(unquote(argument))
                else:
                    warnings.append(f"Line {line}: PARAMETER {name} is not applied.")
            except ValueError as exc:
                raise StoreError(f"Modelfile line {line}: invalid {name} value.") from exc
        else:
            warnings.append(f"Line {line}: {key} is not applied."
                            + (" Infernik uses the checkpoint's native chat template." if key == "TEMPLATE" else ""))
    if not sources:
        raise StoreError("Modelfile must name a local checkpoint with FROM.")
    main = projector = draft = None
    if len(sources) == 1 and sources[0].is_dir():
        main = sources[0]
        warnings.extend(f"Setting {key} is not applied to Transformers checkpoints." for key in mapped)
        mapped = {}
    else:
        for source in sources:
            if not source.is_file() or source.suffix.lower() != ".gguf":
                raise StoreError("Use a single checkpoint directory, or local GGUF files in FROM.")
            tags = metadata(source)
            arch = tags.get("general.architecture")
            if tags.get("general.type") == "mmproj" or arch == "clip":
                if projector:
                    raise StoreError("Modelfile contains more than one vision projector.")
                projector = source
            elif tags.get("split.no", 0) != 0:
                continue
            elif arch == "dspark" or (arch == "dflash" and "dflash.has_confidence_head" in tags):
                if draft:
                    raise StoreError("Modelfile contains more than one DSpark draft.")
                draft = source
            else:
                if main:
                    raise StoreError("Modelfile contains more than one main model or an unrecognized draft.")
                main = source
    if main is None:
        raise StoreError("Modelfile does not identify a primary model or its first shard.")
    if draft:
        mapped["speculative"] = "dspark"
    mapped = options(mapped)
    spec, root = local_model(alias, main, projector=projector, draft=draft, gguf_options=mapped)
    selected = validate_installation(spec, root)
    if selected is not None and set(sources) - set(selected):
        raise StoreError("A FROM file does not belong to the selected GGUF bundle.")
    result = {"source": str(main), "projector": str(projector) if projector else None,
              "draft": str(draft) if draft else None, "gguf_options": mapped, "warnings": warnings,
              "backend": spec.backend, "task": spec.task, "files": [str(file) for file in selected or [main]]}
    result["review"] = sha256(raw + json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result
