"""Model registry and verified, volume-independent storage."""
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from uuid import uuid4

from .gguf import bundle as gguf_bundle
from .gguf_options import FIELDS as GGUF_FIELDS, decode as decode_gguf_options, encode as encode_gguf_options
from .decision_profiles import decode_profile, selected_profile
from .settings import Settings, atomic_write, literal, load_settings, read_toml, state_lock, update_settings, write_settings


class StoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    source: str
    repository: str
    revision: str
    task: str = "text"
    backend: str = "transformers"
    entrypoint: str = ""
    projector: str = ""
    decision_profile: str = ""
    draft: str = ""
    gguf_options: str = ""
    use_hub_kernels: bool = False

    def __post_init__(self):
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", self.alias):
            raise StoreError("Use a lowercase model alias (letters, digits, dots, underscores, or dashes).")
        if self.source not in {"local", "hf", "modelscope"} or self.task not in {"text", "vision"}:
            raise StoreError("Unknown model source or task.")
        if not self.repository or not self.revision:
            raise StoreError("A source and resolved revision are required.")
        if self.backend not in {"transformers", "gguf"}:
            raise StoreError("Unsupported inference backend.")
        if type(self.use_hub_kernels) is not bool or (self.use_hub_kernels and self.backend != "transformers"):
            raise StoreError("Hub kernels require a boolean setting on a Transformers model.")
        if self.backend == "gguf" and (not self.entrypoint or bool(self.projector) != (self.task == "vision")):
            raise StoreError("A GGUF deployment needs a model file and an explicit projector for vision.")
        if self.decision_profile:
            if self.backend != "transformers":
                raise StoreError("Decision profiles apply only to Transformers models.")
            decode_profile(self.decision_profile)
        if self.draft or self.gguf_options:
            if self.backend != "gguf":
                raise StoreError("Drafts and GGUF settings apply only to GGUF models.")
            mode = decode_gguf_options(self.gguf_options).get("speculative", "none")
            if mode == "dspark" and not self.draft:
                raise StoreError("DSpark requires a separate draft GGUF.")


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
    index = path / "model.safetensors.index.json"
    if index.is_file():
        try:
            weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if not isinstance(weights, dict) or not weights:
                raise ValueError("empty weight map")
            shards = set(weights.values())
            for shard in sorted(shards):
                if not isinstance(shard, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", shard):
                    raise ValueError("invalid shard filename")
                if not (path / shard).is_file():
                    raise StoreError(f"Snapshot is missing a safetensors shard: {shard}")
        except (KeyError, TypeError, ValueError) as exc:
            raise StoreError("Snapshot has an invalid model.safetensors.index.json.") from exc


def validate_installation(spec, path):
    if spec.backend == "gguf":
        return gguf_bundle(path, spec.entrypoint, spec.projector, spec.draft)
    validate_snapshot(path)
    return None


def local_model(alias, source, task="text", projector=None, *, reference=False, decision_profile=None,
                draft=None, gguf_options=None):
    source = Path(source).expanduser().resolve(strict=True)
    revision = "local-reference" if reference else "local"
    if source.is_file() and source.suffix.lower() == ".gguf":
        if decision_profile:
            raise StoreError("GGUF decision behavior is configured by the model and llama-server.")
        sidecar = Path(projector).expanduser().resolve(strict=True) if projector else None
        if sidecar is not None and sidecar.parent != source.parent:
            raise StoreError("Keep the projector file next to the GGUF model.")
        drafter = Path(draft).expanduser().resolve(strict=True) if draft else None
        if drafter is not None and drafter.parent != source.parent:
            raise StoreError("Keep the draft file next to the GGUF model.")
        task = "vision" if sidecar else task
        return ModelSpec(alias, "local", str(source), revision, task, "gguf", source.name,
                         sidecar.name if sidecar else "", draft=drafter.name if drafter else "",
                         gguf_options=encode_gguf_options(gguf_options)), source.parent
    if projector or draft or gguf_options:
        raise StoreError("Projectors, drafts and GGUF settings are only available for GGUF files.")
    return ModelSpec(alias, "local", str(source), revision, task,
                     decision_profile=selected_profile(decision_profile)), source


class Store:
    def __init__(self, home=None):
        self.home = Path(home or os.environ.get("INFERNIK_HOME") or Path.home() / ".infernik").expanduser().resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.locks = self.home / "locks"
        self.locks.mkdir(exist_ok=True)
        self.catalog = self.home / "models.toml"
        with state_lock(self.home):
            self._initialize()

    def _initialize(self):
        config = self.home / "infernik.toml"
        legacy = self.home / "registry.sqlite3"
        inventory, root = {}, ""
        if legacy.exists() and (not config.exists() or not self.catalog.exists()):
            with closing(sqlite3.connect(legacy, timeout=10)) as db:
                tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "models" in tables:
                    for alias, spec, path, files, placement in db.execute("SELECT alias,spec,path,manifest,placement FROM models"):
                        inventory[alias] = dict(json.loads(spec), path=path, manifest=json.loads(files), placement=placement)
                if "settings" in tables:
                    row = db.execute("SELECT value FROM settings WHERE key='model_root'").fetchone()
                    root = row[0] if row else ""
        if not config.exists():
            write_settings(self.home, Settings(model_root=root))
        if not self.catalog.exists():
            self._write_catalog(inventory)
        if legacy.exists():
            backup = self.home / "registry.pre-toml.sqlite3"
            if not backup.exists():
                legacy.rename(backup)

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
        root = self.settings().model_root
        return Path(root).expanduser().resolve() if root else self.home / "models"

    def settings(self):
        return load_settings(self.home)

    def configure(self, changes):
        return update_settings(self.home, changes)

    def set_default(self, root):
        root = Path(root).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        self.configure({"model_root": str(root)})
        return root

    @staticmethod
    def _decode(row):
        spec = ModelSpec(**{key: row[key] for key in ModelSpec.__dataclass_fields__ if key in row})
        return Installation(spec, Path(row["path"]), row["manifest"], row["placement"])

    def _read_catalog(self):
        raw = read_toml(self.catalog)
        if raw.get("schema") != 1:
            raise StoreError("Unsupported models.toml catalog schema.")
        return raw.get("models", {})

    def _write_catalog(self, rows):
        parts = ["# Managed by Infernik. Do not edit.\nschema = 1\n"]
        for alias, row in sorted(rows.items()):
            key = literal(alias)
            parts.append(f"\n[models.{key}]\n")
            parts.extend(f"{name} = {literal(value)}\n" for name, value in row.items() if name != "manifest")
            parts.append(f"\n[models.{key}.manifest]\n")
            parts.extend(f"{literal(name)} = {literal(value)}\n" for name, value in sorted(row["manifest"].items()))
        atomic_write(self.catalog, "".join(parts))

    def get(self, alias):
        with state_lock(self.home):
            row = self._read_catalog().get(alias)
        if row is None:
            raise StoreError(f"Model '{alias}' is not installed.")
        return self._decode(row)

    def list(self):
        with state_lock(self.home):
            rows = self._read_catalog()
        return [self._decode(rows[key]) for key in sorted(rows)]

    def _save(self, spec, path, files, placement):
        with state_lock(self.home):
            rows = self._read_catalog()
            candidate = path.resolve()
            for alias, row in rows.items():
                if alias == spec.alias or not (placement == "reference" or row["placement"] == "reference"):
                    continue
                other = Path(row["path"]).resolve()
                if candidate.is_relative_to(other) or other.is_relative_to(candidate):
                    if placement == row["placement"] == "reference":
                        continue
                    raise StoreError(f"The path overlaps with model '{alias}'. Managed and referenced models cannot share directories.")
            rows[spec.alias] = dict(asdict(spec), path=str(path), manifest=files, placement=placement)
            self._write_catalog(rows)

    def _stage(self, spec, source, root, expected, placement):
        with state_lock(self.home):
            for alias, row in self._read_catalog().items():
                if row["placement"] == "reference" and root.is_relative_to(Path(row["path"]).resolve()):
                    raise StoreError(f"Cannot write managed files inside referenced model '{alias}'.")
        root.mkdir(parents=True, exist_ok=True)
        final = root / f"{spec.alias}-{uuid4().hex[:16]}"
        with tempfile.TemporaryDirectory(prefix=".infernik-stage-", dir=root) as temp:
            staged = Path(temp) / "snapshot"
            staged.mkdir()
            selected = []
            bundle = validate_installation(spec, source)
            for file in bundle if bundle is not None else source.rglob("*"):
                relative = file.relative_to(source)
                if file.is_file() and (bundle is not None or eligible(relative)):
                    if file.is_symlink():
                        raise StoreError(f"Cannot import linked model file: {relative}")
                    selected.append((file, relative))
            if shutil.disk_usage(root).free < sum(file.stat().st_size for file, _ in selected):
                raise StoreError(f"Not enough free space in {root}.")
            for file, relative in selected:
                target = staged / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)
            validate_installation(spec, staged)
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
            validate_installation(spec, source)
            target = Path(root).expanduser().resolve() if root else self.default_root()
            if target.is_relative_to(source):
                raise StoreError("Storage root cannot be inside the source snapshot.")
            return self._stage(spec, source, target, None, "override" if root else "default")

    def register(self, alias, source, task="text", projector=None, *, decision_profile=None,
                 draft=None, gguf_options=None):
        """Add a reference without taking ownership of any checkpoint files."""
        with self.lease(alias):
            if any(item.spec.alias == alias for item in self.list()):
                raise StoreError(f"Model '{alias}' already exists. Choose another alias.")
            spec, source = local_model(alias, source, task, projector, reference=True,
                                       decision_profile=decision_profile, draft=draft, gguf_options=gguf_options)
            validate_installation(spec, source)
            self._save(spec, source, {}, "reference")
            return self.get(alias)

    def configure_gguf(self, alias, changes):
        if not isinstance(changes, dict) or set(changes) - GGUF_FIELDS:
            raise StoreError("Unknown GGUF settings.")
        with self.lease(alias):
            old = self.get(alias)
            if old.spec.backend != "gguf":
                raise StoreError("Only GGUF models have llama-server settings.")
            existing = decode_gguf_options(old.spec.gguf_options)
            for key, value in changes.items():
                if value is None:
                    existing.pop(key, None)
                else:
                    existing[key] = value
            spec = replace(old.spec, gguf_options=encode_gguf_options(existing))
            self._save(spec, old.path, old.manifest, old.placement)
            return decode_gguf_options(spec.gguf_options)

    def configure_transformers(self, alias, *, use_hub_kernels):
        with self.lease(alias):
            old = self.get(alias)
            if old.spec.backend != "transformers":
                raise StoreError("Hub kernels are only available for Transformers models.")
            spec = replace(old.spec, use_hub_kernels=use_hub_kernels)
            self._save(spec, old.path, old.manifest, old.placement)
            return {"use_hub_kernels": spec.use_hub_kernels}

    def set_decision_profile(self, alias, selection):
        with self.lease(alias):
            old = self.get(alias)
            if old.spec.backend != "transformers":
                raise StoreError("Decision profiles apply only to Transformers models.")
            spec = replace(old.spec, decision_profile=selected_profile(selection))
            self._save(spec, old.path, old.manifest, old.placement)

    def unregister(self, alias):
        """Remove a reference only; never touch its source directory."""
        with self.lease(alias), state_lock(self.home):
            rows = self._read_catalog()
            if alias not in rows:
                raise StoreError(f"Model '{alias}' is not installed.")
            if rows[alias]["placement"] != "reference":
                raise StoreError("unregister only removes in-place registrations.")
            del rows[alias]
            self._write_catalog(rows)

    def move(self, alias, root, *, placement="override"):
        with self.lease(alias):
            old = self.get(alias)
            if old.placement == "reference":
                raise StoreError("Infernik does not move referenced files. Import a managed copy or unregister and register the new path.")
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

    def remove(self, alias, *, confirmed=False):
        """Forget a reference, or delete a verified copy owned by Infernik."""
        with self.lease(alias), state_lock(self.home):
            rows = self._read_catalog()
            if alias not in rows:
                raise StoreError(f"Model '{alias}' is not installed.")
            item = self._decode(rows[alias])
            parked = None
            if item.placement != "reference":
                if not confirmed:
                    raise StoreError("This deletes the managed copy. Confirm removal with --yes.")
                path = item.path
                if (not re.fullmatch(re.escape(alias) + r"-[0-9a-f]{16}", path.name)
                        or path.resolve() != path or not path.is_dir()
                        or not item.manifest or manifest(path) != item.manifest):
                    raise StoreError("Managed files are missing, linked, or modified. Nothing was removed.")
                parked = path.with_name(f".infernik-remove-{uuid4().hex}")
                path.rename(parked)
            try:
                del rows[alias]
                self._write_catalog(rows)
            except BaseException:
                if parked is not None:
                    parked.rename(item.path)
                raise
        if parked is not None:
            try:
                shutil.rmtree(parked)
            except OSError:
                return parked
        return None
