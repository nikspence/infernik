"""Shared model lifetime, request serialization, and resource accounting."""
from contextlib import closing, contextmanager
from dataclasses import replace
from threading import Event, Lock
from time import perf_counter
from uuid import uuid4

from .runtime import InferenceError, Result, TransformersWorker
from .store import StoreError, validate_installation
from .systemone import DecisionUnavailable, request as decision_request
from .telemetry import Telemetry
from .tool_calls import ToolCall, ToolError, ToolOutput, ToolRequest, validate_history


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

    @property
    def tool_capable(self):
        return bool(getattr(self.worker, "tool_capable", False))

    @property
    def system_one_capable(self):
        return bool(getattr(self.worker, "system_one_capable", False))

    def decision_events(self, body, request_id, *, principal=None, cancel_event=None):
        if not self.system_one_capable:
            raise DecisionUnavailable("The running model does not support System One decisions.")
        normalized = decision_request(body, vision=self.model.task == "vision")
        normalized["model"] = self.model.alias
        if not self.gate.acquire(blocking=False):
            raise InferenceError("The model is busy. Try again after the active request ends.")
        result, status = None, "error"
        started = perf_counter()
        context = dict(request_id=request_id, session_id=self.session_id, model=self.model.alias,
                       revision=self.model.revision, principal=principal, endpoint="/v1/systemone")
        try:
            if self.transcripts is not None:
                self.transcripts.event("decision_request", **context, request=normalized)
            if cancel_event is not None and cancel_event.is_set():
                status = "cancelled"
                return
            result = self.worker.decide(normalized)
            status = "ok"
        finally:
            try:
                if self.transcripts is not None:
                    self.transcripts.event("decision_reply", **context, status=status,
                                           response=result.payload if result else None)
                inputs, outputs = result.tokens if result else (None, None)
                self.event("decision_finished", request_id=request_id, status=status,
                           elapsed_ms=(perf_counter()-started)*1000, prompt_tokens=inputs,
                           completion_tokens=outputs, resources=self.worker.resources())
            finally:
                self.gate.release()
        yield result

    def stream(self, messages, max_tokens, request_id=None, *, principal=None, tools=None, cancel_event=None):
        if type(max_tokens) is not int or not 1 <= max_tokens <= 2048:
            raise InferenceError("max_tokens must be an integer from 1 to 2048.")
        history = validate_history(messages)
        tools = tools or ToolRequest()
        tool_run = tools.enabled or history
        if tool_run and not self.tool_capable:
            raise ToolError("The running model does not support tool calling.")
        if not self.gate.acquire(blocking=False):
            raise InferenceError("The model is busy. Try again after the active request ends.")
        cancel = cancel_event if cancel_event is not None else Event()
        started = perf_counter()
        last_sample = started
        request_id = request_id or uuid4().hex
        status, result = "cancelled", None
        transcript_started = False
        reply = [] if self.transcripts is not None else None
        calls = []
        decoder = ToolOutput(tools) if tool_run and not getattr(self.worker, "native_tool_calls", False) else None
        context = dict(request_id=request_id, session_id=self.session_id, model=self.model.alias,
                       revision=self.model.revision, principal=principal)
        try:
            if self.transcripts is not None:
                self.transcripts.event("conversation_request", **context, messages=messages, max_tokens=max_tokens,
                                       tools=tools.definitions, tool_choice=tools.required_name or tools.choice)
                transcript_started = True
            before = self.worker.resources()
            self.event("request_started", request_id=request_id, resources=before)
            options = {"tools": tools} if tool_run else {}
            with closing(self.worker.stream(messages, max_tokens, cancel, **options)) as events:
                for event in events:
                    now = perf_counter()
                    if now - last_sample >= 1:
                        self.event("resource_sample", request_id=request_id, elapsed_ms=(now-started)*1000,
                                   resources=self.worker.resources())
                        last_sample = now
                    if decoder is not None and isinstance(event, str):
                        outgoing = decoder.feed(event)
                    elif decoder is not None and isinstance(event, Result):
                        outgoing = list(decoder.finish(complete=event.finish_reason != "cancelled"))
                        if decoder.calls and event.finish_reason != "cancelled":
                            event = replace(event, finish_reason="tool_calls")
                        outgoing.append(event)
                    else:
                        outgoing = (event,)
                    for piece in outgoing:
                        if isinstance(piece, ToolCall):
                            calls.append(piece)
                        if reply is not None and isinstance(piece, str):
                            reply.append(piece)
                        if isinstance(piece, Result):
                            status = "cancelled" if piece.finish_reason == "cancelled" else "ok"
                            result = piece
                        yield piece
        except Exception:
            status = "error"
            raise
        finally:
            cancel.set()
            try:
                if transcript_started:
                    self.transcripts.event("conversation_reply", **context, status=status,
                                           reply="".join(reply), finish_reason=result.finish_reason if result else None,
                                           tool_calls=[call.chat() for call in calls])
                elapsed = (perf_counter() - started) * 1000
                resources = self.worker.resources()
                decode_ms = (result.generation_ms - result.first_token_ms
                             if result and result.first_token_ms is not None else None)
                rate = ((result.completion_tokens - 1) * 1000 / decode_ms
                        if decode_ms and decode_ms > 0 and result.completion_tokens is not None
                        and result.completion_tokens > 1 else None)
                self.event("request_finished", request_id=request_id, status=status, elapsed_ms=elapsed,
                           prompt_tokens=result.prompt_tokens if result else None,
                           completion_tokens=result.completion_tokens if result else None,
                           first_token_ms=result.first_token_ms if result else None,
                           generation_ms=result.generation_ms if result else None,
                           decode_tokens_per_second=rate, resources=resources)
            finally:
                self.gate.release()


@contextmanager
def open_session(store, alias, device, transcript_policy=None, *, threads=None, gpu_count=None):
    with store.lease(alias):
        install = store.get(alias)
        if not install.path.is_dir():
            raise StoreError(f"Model directory is unavailable: {install.path}. Check that its drive is mounted.")
        validate_installation(install.spec, install.path)
        telemetry = Telemetry(store.home / "logs" / "inference.jsonl")
        started = perf_counter()
        if install.spec.backend == "gguf":
            from .llama_worker import LlamaWorker
            worker = LlamaWorker(install, store.home, store.settings(), device, threads=threads, gpu_count=gpu_count)
        else:
            worker = TransformersWorker(install, device, threads=threads, gpu_count=gpu_count)
        try:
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
        finally:
            close_worker = getattr(worker, "close", None)
            if close_worker is not None:
                close_worker()
