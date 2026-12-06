"""Server-only access policy, explicit deployments, and usage records."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
from time import time

from .store import Store, StoreError


NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
DEVICE = re.compile(r"cpu|mps|cuda:[0-9]+(?:,[0-9]+)*")


def digest(token):
    return hashlib.sha256(token.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Principal:
    name: str
    admin: bool


@dataclass(frozen=True)
class Deployment:
    model: str
    device: str
    threads: int


class ServerState:
    def __init__(self, home=None):
        self.store = Store(home or os.environ.get("INFERNIK_SERVER_HOME") or Path.home() / ".infernik-server")
        self.home = self.store.home
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS principals (
                    name TEXT PRIMARY KEY, admin INTEGER NOT NULL, token_hash TEXT UNIQUE
                );
                CREATE TABLE IF NOT EXISTS grants (
                    name TEXT REFERENCES principals(name), model TEXT NOT NULL, PRIMARY KEY(name,model)
                );
                CREATE TABLE IF NOT EXISTS deployments (
                    model TEXT PRIMARY KEY, device TEXT NOT NULL, threads INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS usage (
                    request_id TEXT PRIMARY KEY, created REAL NOT NULL, principal TEXT NOT NULL,
                    model TEXT NOT NULL, revision TEXT, endpoint TEXT NOT NULL, status TEXT NOT NULL,
                    prompt_tokens INTEGER, completion_tokens INTEGER, elapsed_ms REAL
                );
                CREATE TABLE IF NOT EXISTS audit (
                    created REAL NOT NULL, action TEXT NOT NULL, detail TEXT NOT NULL
                );
            """)

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.home / "server.sqlite3", timeout=15)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    @contextmanager
    def gateway_lock(self):
        with closing(sqlite3.connect(self.home / "locks" / "gateway.sqlite3", timeout=0)) as lock:
            try:
                lock.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise StoreError("A gateway is already running for this server directory.") from exc
            yield

    @staticmethod
    def _audit(db, action, **fields):
        db.execute("INSERT INTO audit VALUES (?,?,?)", (time(), action, json.dumps(fields)))

    def issue(self, name, *, admin=False, rotate=False):
        if not NAME.fullmatch(name):
            raise StoreError("Use a lowercase username or service name.")
        token = "inf_" + secrets.token_urlsafe(32)
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT admin FROM principals WHERE name=?", (name,)).fetchone()
            if rotate:
                if row is None:
                    raise StoreError(f"Unknown principal '{name}'.")
                db.execute("UPDATE principals SET token_hash=? WHERE name=?", (digest(token), name))
            else:
                if row is not None:
                    raise StoreError("Principal already exists. Rotate its key to replace it.")
                db.execute("INSERT INTO principals VALUES (?,?,?)", (name, int(admin), digest(token)))
            self._audit(db, "key_rotated" if rotate else "principal_created", principal=name,
                        admin=bool(row["admin"]) if row is not None else admin)
        return token

    def revoke(self, name):
        with self.db() as db:
            cursor = db.execute("UPDATE principals SET token_hash=NULL WHERE name=?", (name,))
            if not cursor.rowcount:
                raise StoreError(f"Unknown principal '{name}'.")
            self._audit(db, "key_revoked", principal=name)

    def principals(self):
        with self.db() as db:
            return [dict(row) for row in db.execute(
                "SELECT name,admin,token_hash IS NOT NULL AS active FROM principals ORDER BY name")]

    def authenticate(self, header):
        if not isinstance(header, str) or not re.fullmatch(r"Bearer inf_[A-Za-z0-9_-]{43}", header):
            return None
        with self.db() as db:
            row = db.execute("SELECT name,admin FROM principals WHERE token_hash=?", (digest(header[7:]),)).fetchone()
        return Principal(row["name"], bool(row["admin"])) if row is not None else None

    def grant(self, name, model, allow=True):
        if allow:
            self.store.get(model)
        with self.db() as db:
            if not db.execute("SELECT 1 FROM principals WHERE name=?", (name,)).fetchone():
                raise StoreError(f"Unknown principal '{name}'.")
            if allow:
                db.execute("INSERT OR IGNORE INTO grants VALUES (?,?)", (name, model))
            else:
                db.execute("DELETE FROM grants WHERE name=? AND model=?", (name, model))
            self._audit(db, "model_granted" if allow else "model_denied", principal=name, model=model)

    def allowed(self, principal):
        if principal.admin:
            return {item.spec.alias for item in self.store.list()}
        with self.db() as db:
            return {row["model"] for row in db.execute("SELECT model FROM grants WHERE name=?", (principal.name,))}

    def deploy(self, model, device, threads):
        self.store.get(model)
        if not DEVICE.fullmatch(device) or not 1 <= threads <= 256:
            raise StoreError("Use cpu, mps, cuda:N, or cuda:N,M, and 1–256 CPU threads.")
        if device.startswith("cuda:"):
            ids = [int(value) for value in device[5:].split(",")]
            if len(set(ids)) != len(ids):
                raise StoreError("Select each CUDA device only once.")
            device = "cuda:" + ",".join(map(str, ids))
        with self.db() as db:
            db.execute("INSERT OR REPLACE INTO deployments VALUES (?,?,?)", (model, device, threads))
            self._audit(db, "deployment_configured", model=model, device=device, threads=threads)

    def undeploy(self, model):
        with self.db() as db:
            db.execute("DELETE FROM deployments WHERE model=?", (model,))
            self._audit(db, "deployment_removed", model=model)

    def deployments(self):
        with self.db() as db:
            return [Deployment(**dict(row)) for row in db.execute("SELECT * FROM deployments ORDER BY model")]

    def begin(self, request_id, principal, model, endpoint, status, revision=None):
        with self.db() as db:
            db.execute("INSERT INTO usage VALUES (?,?,?,?,?,?,?,NULL,NULL,NULL)",
                       (request_id, time(), principal, model, revision, endpoint, status))

    def finish(self, request_id, status, elapsed_ms, prompt_tokens=None, completion_tokens=None):
        with self.db() as db:
            db.execute("""UPDATE usage SET status=?, elapsed_ms=?, prompt_tokens=?, completion_tokens=?
                          WHERE request_id=?""", (status, elapsed_ms, prompt_tokens, completion_tokens, request_id))

    def report(self):
        with self.db() as db:
            return [dict(row) for row in db.execute("""
                SELECT principal, model, revision, status, COUNT(*) AS requests,
                       SUM(prompt_tokens) AS prompt_tokens, SUM(completion_tokens) AS completion_tokens,
                       COUNT(prompt_tokens) AS requests_with_usage
                FROM usage GROUP BY principal, model, revision, status ORDER BY principal,model,status
            """)]

    def audit(self):
        with self.db() as db:
            return [{"created": row["created"], "action": row["action"], **json.loads(row["detail"])}
                    for row in db.execute("SELECT * FROM audit ORDER BY rowid")]
