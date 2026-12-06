"""Validated settings and atomic TOML persistence."""
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, fields, replace
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
import tomllib


def literal(value):
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, bool):
        return str(value).lower()
    if type(value) is int:
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(map(literal, value)) + "]"
    raise TypeError(f"Unsupported TOML value: {type(value).__name__}")


def atomic_write(path, content):
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                prefix=f".{path.name}-", dir=path.parent, delete=False) as output:
            temp = Path(output.name)
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


@contextmanager
def state_lock(home):
    with closing(sqlite3.connect(home / "locks" / "state.sqlite3", timeout=15)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        yield


def read_toml(path):
    try:
        with path.open("rb") as source:
            return tomllib.load(source)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


@dataclass(frozen=True)
class Settings:
    model_root: str = ""
    model: str = ""
    device: str = "auto"
    port: int = 8080
    open_browser: bool = False
    max_tokens: int = 256
    log_conversations: bool = False
    log_max_mib: int = 64
    log_retention_days: int = 30
    log_max_archives: int = 10
    llama_server: str = ""
    gguf_context: int = 4096

    def __post_init__(self):
        for field in fields(self):
            if type(getattr(self, field.name)) is not type(field.default):
                raise ValueError(f"{field.name} must be {type(field.default).__name__}.")
        if self.device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError("device must be auto, cpu, cuda, or mps.")
        if not 1 <= self.port <= 65535 or not 1 <= self.max_tokens <= 2048:
            raise ValueError("Use a port from 1 to 65535 and max_tokens from 1 to 2048.")
        if min(self.log_max_mib, self.log_retention_days, self.log_max_archives) < 1:
            raise ValueError("Conversation log limits must be positive.")
        if not 256 <= self.gguf_context <= 1_048_576:
            raise ValueError("gguf_context must be between 256 and 1048576 tokens.")
        if self.llama_server and not Path(self.llama_server).expanduser().is_absolute():
            raise ValueError("llama_server must be an absolute path or empty to use PATH.")
        if self.model_root and not Path(self.model_root).expanduser().is_absolute():
            raise ValueError("model_root must be an absolute path, a home-relative path such as ~/models, or empty.")

    def transcript_policy(self):
        from .transcripts import TranscriptPolicy
        if self.log_conversations:
            return TranscriptPolicy(self.log_max_mib * 1024 * 1024, self.log_retention_days, self.log_max_archives)
        return None


def load_settings(home):
    raw = read_toml(home / "infernik.toml")
    unknown = set(raw) - {field.name for field in fields(Settings)}
    if unknown:
        raise ValueError(f"infernik.toml: unknown settings: {', '.join(sorted(unknown))}")
    return Settings(**raw)


def write_settings(home, settings):
    text = "# Infernik settings. Manage these in browser Settings or edit while Infernik is stopped.\n"
    atomic_write(home / "infernik.toml", text + "".join(f"{key} = {literal(value)}\n"
                                                       for key, value in asdict(settings).items()))


def update_settings(home, changes):
    with state_lock(home):
        current = load_settings(home)
        if set(changes) - asdict(current).keys():
            raise ValueError("Unknown configuration option.")
        updated = replace(current, **changes)
        write_settings(home, updated)
        return updated
