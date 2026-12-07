"""Inspect local GGUF files without loading any tensors."""
from pathlib import Path
import re
import struct


class GGUFError(ValueError):
    pass


TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf", re.I)


def metadata(path):
    """Return only catalog metadata, with bounded reads for malformed headers."""
    size = path.stat().st_size
    with path.open("rb") as data:
        def number(fmt):
            return struct.unpack(order + fmt, data.read(struct.calcsize(fmt)))[0]

        def skip(n):
            if n > size - data.tell():
                raise GGUFError("Truncated GGUF metadata.")
            data.seek(n, 1)

        def string(read=False):
            length = number("Q")
            if not read:
                skip(length)
                return None
            if length > 4096 or length > size - data.tell():
                raise GGUFError("Invalid GGUF metadata string.")
            return data.read(length).decode("utf-8")

        try:
            if data.read(4) != b"GGUF":
                raise GGUFError("Invalid GGUF signature.")
            order = "<"
            version = number("I")
            if version == 3 << 24:
                order, version = ">", 3
            if version not in (2, 3):
                raise GGUFError(f"Unsupported GGUF version: {version}.")
            tensors, count = number("Q"), number("Q")
            if not 0 < tensors <= 10_000_000 or count > 65_536:
                raise GGUFError("Invalid GGUF metadata counts.")
            values = {}
            for _ in range(count):
                key, kind = string(True), number("I")
                wanted = key in {"general.architecture", "general.type", "split.no", "split.count",
                                 "dflash.has_confidence_head"}
                if kind in TYPES:
                    value = number(TYPES[kind])
                elif kind == 8:
                    value = string(wanted)
                elif kind == 9 and not wanted:
                    item, length = number("I"), number("Q")
                    if item in TYPES:
                        skip(length * struct.calcsize(TYPES[item]))
                    elif item == 8 and length <= 2_000_000:
                        for _ in range(length):
                            string()
                    else:
                        raise GGUFError("Unsupported GGUF metadata array.")
                    value = None
                else:
                    raise GGUFError("Invalid GGUF metadata type.")
                if wanted:
                    if key in values:
                        raise GGUFError("Duplicate GGUF metadata key.")
                    values[key] = value
            return values
        except (struct.error, UnicodeError) as exc:
            raise GGUFError("Truncated or invalid GGUF metadata.") from exc


def bundle(root, entrypoint, projector="", draft=""):
    if not entrypoint or Path(entrypoint).name != entrypoint or not entrypoint.lower().endswith(".gguf"):
        raise GGUFError("Select a local model .gguf file.")
    if projector and (Path(projector).name != projector or not projector.lower().endswith(".gguf")):
        raise GGUFError("Select a local projector .gguf file next to the model.")
    first = root / entrypoint
    info = metadata(first)
    if info.get("general.type") == "mmproj" or info.get("general.architecture") == "clip":
        raise GGUFError("The model file is a projector. Select the main model and pass the projector separately.")
    count = info.get("split.count", 1)
    if type(count) is not int or not 1 <= count <= 1024:
        raise GGUFError("Invalid GGUF shard count.")
    files = [first]
    if count > 1:
        match = SPLIT.fullmatch(entrypoint)
        if not match or int(match[2]) != 1 or int(match[3]) != count or info.get("split.no") != 0:
            raise GGUFError("Select the first shard with the standard -00001-of-NNNNN.gguf filename.")
        for index in range(2, count + 1):
            shard = root / f"{match[1]}-{index:05d}-of-{count:05d}{first.suffix}"
            if not shard.is_file():
                raise GGUFError(f"Missing GGUF shard: {shard.name}")
            other = metadata(shard)
            if (other.get("split.count") != count or other.get("split.no") != index - 1
                    or other.get("general.architecture") != info.get("general.architecture")):
                raise GGUFError(f"Unexpected GGUF shard metadata: {shard.name}")
            files.append(shard)
    if projector:
        sidecar = root / projector
        info = metadata(sidecar)
        if info.get("general.type") != "mmproj" and info.get("general.architecture") != "clip":
            raise GGUFError("Selected projector does not identify itself as a multimodal projector.")
        files.append(sidecar)
    if draft:
        drafts = bundle(root, draft)
        if set(drafts) & set(files):
            raise GGUFError("Draft files must be distinct from the base model and projector.")
        files.extend(drafts)
    return files
