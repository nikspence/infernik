"""Shared model management commands and bounded browser job state."""
from dataclasses import asdict
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from .store import StoreError, local_model
from .gguf_options import decode as gguf_options_from


def models(store):
    return [dict(asdict(item.spec), path=str(item.path), placement=item.placement,
                 gguf_options=gguf_options_from(item.spec.gguf_options))
            for item in store.list()]


def apply(store, operation, *, alias, source="", task="text", projector=None,
          revision=None, storage=None, decision_profile=None, confirmed=False, draft=None, gguf_options=None,
          review=None, use_hub_kernels=None):
    if operation in {"preview-modelfile", "register-modelfile", "import-modelfile"}:
        from .modelfile import inspect
        preview = inspect(source, alias)
        if operation == "preview-modelfile":
            return {"preview": preview}
        if review != preview["review"]:
            raise StoreError("The Modelfile changed or was not reviewed. Preview it again.")
        if preview["warnings"] and not confirmed:
            raise StoreError("Review and accept the unsupported Modelfile directives before continuing.")
        return apply(store, operation.removesuffix("-modelfile"), alias=alias, source=preview["source"],
                     task=preview["task"], projector=preview["projector"], draft=preview["draft"],
                     gguf_options=preview["gguf_options"], storage=storage)
    if operation == "register":
        item = store.register(alias, source, task, projector, decision_profile=decision_profile,
                              draft=draft, gguf_options=gguf_options)
    elif operation == "import":
        spec, directory = local_model(alias, source, task, projector, decision_profile=decision_profile,
                                      draft=draft, gguf_options=gguf_options)
        item = store.install(spec, directory, storage)
    elif operation == "pull":
        if draft or gguf_options or projector:
            raise StoreError("GGUF arguments are only available for local models.")
        from .sources import pull
        item = pull(store, alias, source, task, revision, storage, decision_profile=decision_profile)
    elif operation == "move":
        item, leftover = store.move(alias, storage)
        return {"path": str(item.path), "leftover": str(leftover) if leftover else None}
    elif operation == "remove":
        leftover = store.remove(alias, confirmed=confirmed)
        return {"leftover": str(leftover) if leftover else None}
    elif operation == "configure-gguf":
        return {"settings": store.configure_gguf(alias, gguf_options or {})}
    elif operation == "configure-transformers":
        return {"settings": store.configure_transformers(alias, use_hub_kernels=use_hub_kernels)}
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
        fields = {"operation", "alias", "source", "task", "projector", "revision", "storage", "confirmed",
                  "draft", "gguf_options", "review", "use_hub_kernels"}
        if (set(body) - fields or any(not isinstance(v, str) for k, v in body.items()
                                      if k not in {"confirmed", "gguf_options", "use_hub_kernels"})
                or type(body.get("confirmed", False)) is not bool
                or ("use_hub_kernels" in body and type(body["use_hub_kernels"]) is not bool)
                or not isinstance(body.get("gguf_options", {}), dict)
                or not body.get("alias")):
            raise StoreError("Send a model alias and supported text fields.")
        operation = body.get("operation")
        actions = {"register": "Validating local files", "import": "Copying and verifying files",
                   "pull": "Downloading and installing", "move": "Moving and verifying files",
                   "remove": "Removing model", "configure-gguf": "Saving GGUF settings",
                   "configure-transformers": "Saving Transformers settings",
                   "preview-modelfile": "Inspecting Modelfile",
                   "register-modelfile": "Registering reviewed Modelfile",
                   "import-modelfile": "Importing reviewed Modelfile"}
        if operation not in actions:
            raise StoreError("Unknown model operation.")
        if operation in ("register", "import", "preview-modelfile", "register-modelfile", "import-modelfile"):
            for key in ("source", "projector", "draft"):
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
