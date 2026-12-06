"""Authenticated, loopback-only shared gateway using the personal API codecs."""
from contextlib import closing, contextmanager
from dataclasses import asdict
from http.server import ThreadingHTTPServer
from threading import Event, Lock
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

from .http import Handler, RouteError
from .runtime import InferenceError, Result
from .server_state import NAME
from .server_workers import PrivateWorker, WorkerBusy, WorkerUnavailable
from .store import StoreError
from .systemone import DecisionResult, DecisionUnavailable
from .tool_calls import ToolError


def https_origin(value):
    if value is None:
        return None
    url = urlsplit(value)
    if (url.scheme != "https" or not url.hostname or url.username or url.password
            or url.path not in ("", "/") or url.query or url.fragment or not url.netloc.isascii()):
        raise ValueError("Public origin must be an HTTPS origin, without credentials or a path.")
    if url.port == 443:
        return f"https://{url.netloc.rsplit(':', 1)[0].lower()}"
    return f"https://{url.netloc.lower()}"


class Gateway(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, port, state, policy, *, public_origin=None, max_tokens=256, per_user=2,
                 worker_factory=PrivateWorker):
        if not 1 <= per_user <= 64:
            raise ValueError("Per-user concurrency must be between 1 and 64.")
        self.state = state
        self.store = self.session = None  # No personal settings routes in shared mode.
        self.max_tokens = max_tokens
        self.per_user = per_user
        self.public_origin = https_origin(public_origin)
        self.stopping = Event()
        self.policy = policy
        self.workers = {}
        self.installations = {}
        self.failed = []
        self.active = {}
        self.active_lock = Lock()
        super().__init__(("127.0.0.1", port), GatewayHandler)
        try:
            for deployment in state.deployments():
                try:
                    self.installations[deployment.model] = state.store.get(deployment.model)
                    self.workers[deployment.model] = worker_factory(state.home, deployment, policy)
                except (StoreError, OSError) as exc:
                    self.failed.append(dict(asdict(deployment), status="failed", error=str(exc)))
        except BaseException:
            self.server_close()
            raise

    @contextmanager
    def slot(self, name):
        with self.active_lock:
            count = self.active.get(name, 0)
            if count >= self.per_user:
                raise RouteError(429, "Principal concurrency limit reached.")
            self.active[name] = count + 1
        try:
            yield
        finally:
            with self.active_lock:
                self.active[name] -= 1
                if not self.active[name]:
                    del self.active[name]

    def server_close(self):
        self.stopping.set()
        for worker in self.workers.values():
            worker.cancel.set()
        super().server_close()
        for worker in self.workers.values():
            worker.close()


class AccountedSession:
    def __init__(self, gateway, principal, model, endpoint):
        self.gateway, self.principal, self.model, self.endpoint = gateway, principal, model, endpoint

    def stream(self, messages, max_tokens, request_id, *, tools=None):
        return self._events(request_id, messages=messages, max_tokens=max_tokens, tools=tools)

    def decision_events(self, body, request_id):
        return self._events(request_id, operation="decision", body=body)

    def _events(self, request_id, **request):
        started = perf_counter()
        model = self.gateway.installations[self.model].spec
        state = self.gateway.state
        worker = self.gateway.workers[self.model]
        state.begin(request_id, self.principal.name, model.alias, self.endpoint, "running", model.revision)
        status, result = "cancelled", None
        try:
            with self.gateway.slot(self.principal.name), closing(worker.stream(
                request_id=request_id, principal=self.principal.name, **request
            )) as events:
                for event in events:
                    if isinstance(event, Result):
                        result = event
                        status = "cancelled" if event.finish_reason == "cancelled" else "ok"
                    elif isinstance(event, DecisionResult):
                        result, status = event, "ok"
                    yield event
        except (WorkerBusy, RouteError) as exc:
            status = "busy"
            raise RouteError(429, str(exc)) from exc
        except WorkerUnavailable as exc:
            status = "unavailable"
            raise RouteError(503, str(exc)) from exc
        except DecisionUnavailable:
            status = "unsupported"
            raise
        except (InferenceError, ToolError):
            status = "invalid"
            raise
        except Exception:
            status = "error"
            raise
        finally:
            tokens = (result.tokens if isinstance(result, DecisionResult)
                      else (result.prompt_tokens, result.completion_tokens) if result else (None, None))
            state.finish(request_id, status, (perf_counter()-started)*1000, *tokens)


class GatewayHandler(Handler):
    def allowed(self):
        if self.server.public_origin:
            external = self.server.public_origin
            if self.headers.get("Host", "").lower() != urlsplit(external).netloc or self.headers.get("Origin") not in (None, external):
                self.error(403, "Use the configured HTTPS origin.")
                return False
        elif not super().allowed():
            return False
        if self.path.startswith(("/v1/", "/admin/")):
            self.principal = self.server.state.authenticate(self.headers.get("Authorization"))
            if self.principal is None:
                self.error(401, "An active Infernik server bearer key is required.")
                return False
            if self.path.startswith("/admin/") and not self.principal.admin:
                self.error(403, "Administrator access is required.")
                return False
        return True

    def select_session(self, model):
        if self.server.stopping.is_set():
            raise RouteError(503, "The gateway is shutting down.")
        if not isinstance(model, str) or not NAME.fullmatch(model):
            raise RouteError(400, "Provide an installed model alias.")
        if model not in self.server.state.allowed(self.principal):
            self.server.state.begin(uuid4().hex, self.principal.name, model, self.path, "denied")
            raise RouteError(403, "This principal is not allowed to use that model.")
        if model not in self.server.workers:
            self.server.state.begin(uuid4().hex, self.principal.name, model, self.path, "unavailable")
            raise RouteError(404, "The model is not deployed.")
        return AccountedSession(self.server, self.principal, model, self.path)

    def do_GET(self):
        if self.path not in {"/api/mode", "/v1/models", "/admin/usage", "/admin/principals",
                             "/admin/deployments", "/admin/audit"}:
            return super().do_GET()
        if not self.allowed():
            return
        state = self.server.state
        if self.path == "/api/mode":
            self.json(200, {"shared": True, "log_conversations": self.server.policy is not None})
        elif self.path == "/v1/models":
            allowed = state.allowed(self.principal)
            models = []
            for alias, worker in self.server.workers.items():
                if alias in allowed:
                    status = worker.snapshot()
                    model = self.server.installations[alias].spec
                    models.append({"id": alias, "object": "model", "owned_by": "infernik",
                                   "task": model.task, "status": status["status"], "backend": model.backend,
                                   "capabilities": {"tool_calling": status.get("tool_calling", False),
                                                    "system_one": status.get("system_one", False)}})
            self.json(200, {"object": "list", "data": models})
        elif self.path == "/admin/usage":
            self.json(200, {"data": state.report()})
        elif self.path == "/admin/principals":
            self.json(200, {"data": state.principals()})
        elif self.path == "/admin/audit":
            self.json(200, {"data": state.audit()})
        else:
            self.json(200, {"data": self.server.failed + [dict(asdict(worker.deployment), **worker.snapshot())
                                                          for worker in self.server.workers.values()]})
