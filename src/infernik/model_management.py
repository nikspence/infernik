"""Shared model management commands and bounded browser job state."""
from dataclasses import asdict
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from .store import StoreError, local_model


def models(store):
    return [dict(asdict(item.spec), path=str(item.path), placement=item.placement)
            for item in store.list()]


def apply(store, operation, *, alias, source="", task="text", projector=None,
          revision=None, storage=None, decision_profile=None, confirmed=False):
    if operation == "register":
        item = store.register(alias, source, task, projector, decision_profile=decision_profile)
    elif operation == "import":
        spec, directory = local_model(alias, source, task, projector, decision_profile=decision_profile)
        item = store.install(spec, directory, storage)
    elif operation == "pull":
        from .sources import pull
        item = pull(store, alias, source, task, revision, storage, decision_profile=decision_profile)
    elif operation == "move":
        item, leftover = store.move(alias, storage)
        return {"path": str(item.path), "leftover": str(leftover) if leftover else None}
    elif operation == "remove":
        leftover = store.remove(alias, confirmed=confirmed)
        return {"leftover": str(leftover) if leftover else None}
    else:
        raise StoreError("Unknown model operation.")
    return {"path": str(item.path)}


class Jobs:
    def __init__(self, store):
        self.store = store
        self.lock = Lock()
        self.rows = {}
        self.thread = None

    def get(self, key):
        with self.lock:
            row = self.rows.get(key)
            return dict(row) if row else None

    def start(self, body):
        fields = {"operation", "alias", "source", "task", "projector", "revision", "storage", "confirmed"}
        if (set(body) - fields or any(not isinstance(v, str) for k, v in body.items() if k != "confirmed")
                or type(body.get("confirmed", False)) is not bool
                or not body.get("alias")):
            raise StoreError("Send a model alias and supported text fields.")
        operation = body.get("operation")
        actions = {"register": "Validating local files", "import": "Copying and verifying files",
                   "pull": "Downloading and installing", "move": "Moving and verifying files",
                   "remove": "Removing model"}
        if operation not in actions:
            raise StoreError("Unknown model operation.")
        if operation in ("register", "import"):
            for key in ("source", "projector"):
                value = body.get(key)
                if (key == "source" or value) and (not value or not Path(value).expanduser().is_absolute()):
                    raise StoreError("Enter absolute paths on the machine running Infernik.")
        if operation == "move" or body.get("storage"):
            if not body.get("storage") or not Path(body["storage"]).expanduser().is_absolute():
                raise StoreError("Enter an absolute storage directory.")
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise StoreError("Another model operation is in progress.")
            if len(self.rows) >= 32:
                del self.rows[next(iter(self.rows))]
            key = uuid4().hex
            self.rows[key] = {"status": "running", "message": actions[operation]}
            self.thread = Thread(target=self.run, args=(key, body), name="infernik-model-job")
            self.thread.start()
        return key

    def run(self, key, body):
        try:
            row = {"status": "complete", **apply(self.store, **body)}
        except (StoreError, OSError, ValueError, ImportError) as exc:
            row = {"status": "failed", "message": str(exc)}
        except Exception as exc:
            row = {"status": "failed", "message": f"Model operation failed ({type(exc).__name__})."}
        with self.lock:
            self.rows[key] = row
