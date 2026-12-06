"""Model registry and verified, volume-independent storage."""
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from uuid import uuid4


class StoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    source: str
    repository: str
    revision: str
    task: str = "text"

    def __post_init__(self):
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", self.alias):
            raise StoreError("Use a lowercase model alias (letters, digits, dots, underscores, or dashes).")
        if self.source not in {"local", "hf", "modelscope"} or self.task not in {"text", "vision"}:
            raise StoreError("Unknown model source or task.")
        if not self.repository or not self.revision:
            raise StoreError("A source and resolved revision are required.")


@dataclass(frozen=True)
class Installation:
    spec: ModelSpec
    path: Path
    manifest: dict
    placement: str


def manifest(path):
    result = {}
    for file in sorted(path.rglob("*")):
        if file.is_symlink() or getattr(file, "is_junction", lambda: False)():
            raise StoreError("Managed model directories cannot contain links.")
        if file.is_file():
            with file.open("rb") as data:
                result[file.relative_to(path).as_posix()] = [
                    file.stat().st_size, hashlib.file_digest(data, "sha256").hexdigest()
                ]
    return result


def eligible(relative):
    return (len(relative.parts) == 1 or relative.parts[0] == "additional_chat_templates") and (
        relative.suffix in {".json", ".safetensors", ".model", ".txt", ".tiktoken", ".jinja", ".vocab"}
    )


def validate_snapshot(path):
    if not (path / "config.json").is_file() or not any(path.glob("*.safetensors")):
        raise StoreError("Snapshot needs config.json and root-level safetensors weights.")


class Store:
    def __init__(self, home=None):
        self.home = Path(home or os.environ.get("INFERNIK_HOME") or Path.home() / ".infernik").expanduser().resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.locks = self.home / "locks"
        self.locks.mkdir(exist_ok=True)
        with self.db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS models (alias TEXT PRIMARY KEY, spec TEXT NOT NULL, path TEXT NOT NULL, manifest TEXT NOT NULL, placement TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.home / "registry.sqlite3", timeout=10)) as db, db:
            yield db

    @contextmanager
    def lease(self, alias):
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", alias):
            raise StoreError("Invalid model alias.")
        # A short-lived file with an OS-backed transaction lock. A crashed
        # process releases the lock without a stale PID or timeout heuristic.
        key = hashlib.sha256(alias.encode()).hexdigest()
        with closing(sqlite3.connect(self.locks / f"{key}.sqlite3", timeout=0)) as db:
            try:
                db.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise StoreError(f"Model '{alias}' is busy. Stop the runner or wait for the operation to finish.") from exc
            yield

    def default_root(self):
        with self.db() as db:
            row = db.execute("SELECT value FROM settings WHERE key='model_root'").fetchone()
        return Path(row[0]) if row else self.home / "models"

    def set_default(self, root):
        root = Path(root).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.execute("INSERT OR REPLACE INTO settings VALUES ('model_root', ?)", (str(root),))
        return root

    @staticmethod
    def _decode(row):
        return Installation(ModelSpec(**json.loads(row[0])), Path(row[1]), json.loads(row[2]), row[3])

    def get(self, alias):
        with self.db() as db:
            row = db.execute("SELECT spec,path,manifest,placement FROM models WHERE alias=?", (alias,)).fetchone()
        if row is None:
            raise StoreError(f"Model '{alias}' is not installed.")
        return self._decode(row)

    def list(self):
        with self.db() as db:
            rows = db.execute("SELECT spec,path,manifest,placement FROM models ORDER BY alias").fetchall()
        return [self._decode(row) for row in rows]

    def _save(self, spec, path, files, placement):
        with self.db() as db:
            db.execute("INSERT OR REPLACE INTO models VALUES (?,?,?,?,?)",
                       (spec.alias, json.dumps(asdict(spec)), str(path), json.dumps(files), placement))

    def _stage(self, spec, source, root, expected, placement):
        root.mkdir(parents=True, exist_ok=True)
        final = root / f"{spec.alias}-{uuid4().hex[:16]}"
        with tempfile.TemporaryDirectory(prefix=".infernik-stage-", dir=root) as temp:
            staged = Path(temp) / "snapshot"
            staged.mkdir()
            selected = []
            for file in source.rglob("*"):
                relative = file.relative_to(source)
                if file.is_file() and eligible(relative):
                    if file.is_symlink():
                        raise StoreError(f"Cannot import linked model file: {relative}")
                    selected.append((file, relative))
            if shutil.disk_usage(root).free < sum(file.stat().st_size for file, _ in selected):
                raise StoreError(f"Not enough free space in {root}.")
            for file, relative in selected:
                target = staged / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)
            validate_snapshot(staged)
            files = manifest(staged)
            if expected is not None and files != expected:
                raise StoreError("Model files failed integrity verification. The original remains registered.")
            staged.rename(final)
            try:
                self._save(spec, final, files, placement)
            except BaseException:
                shutil.rmtree(final, ignore_errors=True)
                raise
        return Installation(spec, final, files, placement)

    def install(self, spec, source, root=None):
        with self.lease(spec.alias):
            if any(item.spec.alias == spec.alias for item in self.list()):
                raise StoreError(f"Model '{spec.alias}' already exists. Choose another alias.")
            source = Path(source).resolve(strict=True)
            validate_snapshot(source)
            target = Path(root).expanduser().resolve() if root else self.default_root()
            if target.is_relative_to(source):
                raise StoreError("Storage root cannot be inside the source snapshot.")
            return self._stage(spec, source, target, None, "override" if root else "default")

    def move(self, alias, root, *, placement="override"):
        with self.lease(alias):
            old = self.get(alias)
            root = Path(root).expanduser().resolve()
            if root.is_relative_to(old.path):
                raise StoreError("Storage root cannot be inside the model being moved.")
            if manifest(old.path) != old.manifest:
                raise StoreError("Installed model is missing or modified. The original remains registered.")
            if root == old.path.parent:
                self._save(old.spec, old.path, old.manifest, placement)
                return self.get(alias), None
            new = self._stage(old.spec, old.path, root, old.manifest, placement)
            try:
                shutil.rmtree(old.path)
            except OSError:
                return new, old.path
            return new, None
