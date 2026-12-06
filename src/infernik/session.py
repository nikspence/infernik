"""Shared model lifetime, request serialization, and resource accounting."""
from contextlib import contextmanager
from threading import Event, Lock
from time import perf_counter
from uuid import uuid4

from .runtime import InferenceError, Result, TransformersWorker
from .telemetry import Telemetry


class Session:
    def __init__(self, installation, worker, telemetry, transcripts=None):
        self.model = installation.spec
        self.worker = worker
        self.telemetry = telemetry
        self.transcripts = transcripts
        self.gate = Lock()
        self.session_id = uuid4().hex

    def event(self, name, **data):
        self.telemetry.event(name, session_id=self.session_id, model=self.model.alias,
                             revision=self.model.revision, device=self.worker.device, **data)

    def stream(self, messages, max_tokens, request_id=None, *, principal=None):
        if type(max_tokens) is not int or not 1 <= max_tokens <= 2048:
            raise InferenceError("max_tokens must be an integer from 1 to 2048.")
        if not self.gate.acquire(blocking=False):
            raise InferenceError("The model is busy. Try again after the active request ends.")
        cancel = Event()
        started = perf_counter()
        last_sample = started
        request_id = request_id or uuid4().hex
        status, result = "cancelled", None
        transcript_started = False
        reply = [] if self.transcripts is not None else None
        context = dict(request_id=request_id, session_id=self.session_id, model=self.model.alias,
                       revision=self.model.revision, principal=principal)
        try:
            if self.transcripts is not None:
                self.transcripts.event("conversation_request", **context, messages=messages, max_tokens=max_tokens)
                transcript_started = True
            before = self.worker.resources()
            self.event("request_started", request_id=request_id, resources=before)
            from contextlib import closing
            with closing(self.worker.stream(messages, max_tokens, cancel)) as events:
                for event in events:
                    now = perf_counter()
                    if now - last_sample >= 1:
                        self.event("resource_sample", request_id=request_id, elapsed_ms=(now-started)*1000,
                                   resources=self.worker.resources())
                        last_sample = now
                    if isinstance(event, Result):
                        result = event
                        status = "cancelled" if result.finish_reason == "cancelled" else "ok"
                    elif reply is not None and isinstance(event, str):
                        reply.append(event)
                    yield event
        except Exception:
            status = "error"
            raise
        finally:
            cancel.set()
            try:
                if transcript_started:
                    self.transcripts.event("conversation_reply", **context, status=status,
                                           reply="".join(reply), finish_reason=result.finish_reason if result else None)
                elapsed = (perf_counter() - started) * 1000
                resources = self.worker.resources()
                decode_ms = (result.generation_ms - result.first_token_ms
                             if result and result.first_token_ms is not None else None)
                rate = ((result.completion_tokens - 1) * 1000 / decode_ms
                        if decode_ms and decode_ms > 0 and result.completion_tokens > 1 else None)
                self.event("request_finished", request_id=request_id, status=status, elapsed_ms=elapsed,
                           prompt_tokens=result.prompt_tokens if result else None,
                           completion_tokens=result.completion_tokens if result else None,
                           first_token_ms=result.first_token_ms if result else None,
                           generation_ms=result.generation_ms if result else None,
                           decode_tokens_per_second=rate, resources=resources)
            finally:
                self.gate.release()


@contextmanager
def open_session(store, alias, device, transcript_policy=None):
    with store.lease(alias):
        install = store.get(alias)
        telemetry = Telemetry(store.home / "logs" / "inference.jsonl")
        started = perf_counter()
        worker = TransformersWorker(install, device)
        transcripts = None
        if transcript_policy is not None:
            from .transcripts import Transcripts
            transcripts = Transcripts(store.home / "logs" / "conversations" / "chat.jsonl", transcript_policy)
        session = Session(install, worker, telemetry, transcripts)
        session.event("model_loaded", elapsed_ms=(perf_counter()-started)*1000, resources=worker.resources())
        try:
            yield session
        finally:
            session.event("model_stopped")
