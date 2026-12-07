"""Loopback chat and OpenAI-compatible endpoints for the personal edition."""
from contextlib import closing
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from threading import Event
from time import time
from uuid import uuid4

from .runtime import InferenceError, Result
from .responses import Response, messages_from, output_text
from .tool_calls import ToolCall, ToolError, request_tools
from .systemone import DecisionResult, DecisionUnavailable
from .model_management import Jobs, models
from .store import StoreError


MAX_BODY = 32 * 1024 * 1024
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}


def usage(result):
    if result.prompt_tokens is None or result.completion_tokens is None:
        return None
    return {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens}


class RouteError(InferenceError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class LocalServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, port, session, store=None, max_tokens=256):
        self.session = session
        self.store = store
        self.model_jobs = Jobs(store) if store is not None else None
        self.max_tokens = max_tokens
        self.stopping = Event()
        super().__init__(("127.0.0.1", port), Handler)

    def server_close(self):
        self.stopping.set()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(15)
        super().setup()

    def log_message(self, format, *args):
        pass

    def allowed(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host not in hosts or (origin is not None and origin != f"http://{host}"):
            self.error(403, "Only same-origin loopback requests are allowed.")
            return False
        return True

    def headers_for(self, status, mime, length=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def json(self, status, payload):
        data = json.dumps(payload).encode("utf-8")
        self.headers_for(status, "application/json; charset=utf-8", len(data))
        self.wfile.write(data)

    def error(self, status, message):
        if status == 401:
            data = json.dumps({"error": {"message": message, "type": "authentication_error"}}).encode()
            self.send_response(status)
            self.send_header("WWW-Authenticate", "Bearer")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.json(status, {"error": {"message": message, "type": "invalid_request_error" if status < 500 else "server_error"}})

    def select_session(self, model):
        session = self.server.session
        if session is None:
            raise RouteError(503, "No model is running. Use infernik serve to start one.")
        if model != session.model.alias:
            raise RouteError(404, "That model is not running. Check GET /v1/models.")
        return session

    def do_GET(self):
        if not self.allowed():
            return
        model = self.server.session.model if self.server.session is not None else None
        if self.path == "/v1/models":
            self.json(200, {"object": "list", "data": [] if model is None else [
                {"id": model.alias, "object": "model", "owned_by": "infernik", "task": model.task,
                 "backend": model.backend,
                 "capabilities": {"tool_calling": self.server.session.tool_capable,
                                  "system_one": self.server.session.system_one_capable}}
            ]})
        elif self.path == "/api/mode":
            self.json(200, {"shared": False})
        elif self.path == "/api/models" and self.server.store is not None:
            try:
                self.json(200, {"models": models(self.server.store), "active": model.alias if model else None})
            except (StoreError, OSError, ValueError) as exc:
                self.error(400, str(exc))
        elif self.path.startswith("/api/model-jobs/") and self.server.store is not None:
            row = self.server.model_jobs.get(self.path.removeprefix("/api/model-jobs/"))
            if row is None:
                self.error(404, "Unknown model job.")
            else:
                self.json(200, row)
        elif self.path == "/api/settings" and self.server.store is not None:
            store = self.server.store
            try:
                settings = store.settings()
                invalid = None
            except ValueError as exc:
                from .settings import Settings
                settings, invalid = Settings(), str(exc)
            self.json(200, {"settings": asdict(settings), "invalid": invalid,
                            "models": [item.spec.alias for item in store.list()],
                            "active": {"model": model.alias if model else None, "max_tokens": self.server.max_tokens}})
        elif self.path in STATIC:
            filename, mime = STATIC[self.path]
            content = files("infernik").joinpath("web", filename).read_bytes()
            self.headers_for(200, f"{mime}; charset=utf-8", len(content))
            self.wfile.write(content)
        else:
            self.error(404, "Unknown route.")

    def do_POST(self):
        if not self.allowed():
            return
        settings_route = self.path == "/api/settings" and self.server.store is not None
        model_jobs_route = self.path == "/api/model-jobs" and self.server.store is not None
        responses_route = self.path == "/v1/responses"
        decision_route = self.path == "/v1/systemone"
        if self.path != "/v1/chat/completions" and not any((settings_route, model_jobs_route, responses_route, decision_route)):
            self.error(404, "Unknown route.")
            return
        if self.headers.get_content_type() != "application/json":
            self.error(415, "Send an application/json request.")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= (16_384 if settings_route or model_jobs_route else MAX_BODY):
                self.error(413, "Request body exceeds the limit or is empty.")
                return
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise InferenceError("Send a JSON object.")
            if model_jobs_route:
                try:
                    key = self.server.model_jobs.start(body)
                except StoreError as exc:
                    self.error(400, str(exc))
                else:
                    self.json(202, {"id": key})
                return
            if settings_route:
                store = self.server.store
                if body.get("model") and body["model"] not in [item.spec.alias for item in store.list()]:
                    raise InferenceError("Select an installed default model.")
                self.json(200, {"settings": asdict(store.configure(body))})
                return
            model = body.get("model")
            if decision_route and model is None and self.server.session is not None:
                model = self.server.session.model.alias
            session = self.select_session(model)
            if decision_route:
                with closing(session.decision_events(body, f"decision_{uuid4().hex}")) as events:
                    result = next((event for event in events if isinstance(event, DecisionResult)), None)
                if result is None:
                    raise RouteError(503, "No decision result was returned.")
                self.json(200, result.payload)
                return
            if type(body.get("stream", False)) is not bool:
                raise InferenceError("stream must be a boolean.")
            if responses_route:
                self.create_response(body, session)
                return
            options = body.get("stream_options") or {}
            if not isinstance(options, dict):
                raise InferenceError("stream_options must be an object.")
            request = dict(id=f"chatcmpl-{uuid4().hex}", created=int(time()), model=body["model"])
            events = session.stream(body.get("messages"), body.get("max_completion_tokens",
                                                body.get("max_tokens", self.server.max_tokens)), request["id"],
                                                tools=request_tools(body))
            with closing(events):
                first = next(events)
                if body.get("stream"):
                    self.send_stream(first, events, request, options.get("include_usage") is True)
                else:
                    self.send_completion(first, events, request)
        except (BrokenPipeError, ConnectionError, TimeoutError):
            return
        except RouteError as exc:
            self.error(exc.status, str(exc))
        except DecisionUnavailable as exc:
            self.error(501, str(exc))
        except (ValueError, InferenceError, ToolError) as exc:
            self.error(400, str(exc))
        except Exception:
            self.error(500, "Generation failed. Verify the checkpoint, prompt template, and available memory.")

    def create_response(self, body, session):
        from itertools import chain
        messages = messages_from(body)
        max_tokens = body.get("max_output_tokens", self.server.max_tokens)
        tools = request_tools(body, responses=True)
        response = Response(body["model"], max_tokens, body.get("instructions"), tools)
        with closing(session.stream(messages, max_tokens, response.id, tools=tools)) as events:
            first = next(events)
            if body.get("stream"):
                self.send_response_stream(chain((first,), events), response)
                return
            for event in chain((first,), events):
                if self.server.stopping.is_set():
                    return
                if isinstance(event, str):
                    response.text.append(event)
                elif isinstance(event, ToolCall):
                    response.calls.append(event)
                elif isinstance(event, Result):
                    status = "incomplete" if event.finish_reason == "length" else "completed"
                    self.json(200, response.object(status, event))
                    return
            raise RuntimeError("Worker ended without a generation result.")

    def send_response_stream(self, events, response):
        self.headers_for(200, "text/event-stream; charset=utf-8")

        def send(event_name, **data):
            payload = json.dumps(response.frame(event_name, **data))
            self.wfile.write(f"event: {event_name}\ndata: {payload}\n\n".encode("utf-8"))
            self.wfile.flush()

        indices = {"item_id": response.item_id, "output_index": 0, "content_index": 0}
        send("response.created", response=response.object())
        send("response.in_progress", response=response.object())
        text_open = False

        def start_text():
            send("response.output_item.added", output_index=0, item=response.item("in_progress", []))
            send("response.content_part.added", **indices, part=output_text(""))

        def finish_text(status):
            part = output_text("".join(response.text))
            send("response.output_text.done", **indices, text=part["text"], logprobs=[])
            send("response.content_part.done", **indices, part=part)
            send("response.output_item.done", output_index=0, item=response.item(status, [part]))

        try:
            for event in events:
                if self.server.stopping.is_set():
                    return
                if isinstance(event, str):
                    if not text_open:
                        start_text()
                        text_open = True
                    response.text.append(event)
                    send("response.output_text.delta", **indices, delta=event, logprobs=[])
                elif isinstance(event, ToolCall):
                    if text_open:
                        finish_text("completed")
                        text_open = False
                    index = len(response.calls) + int(bool(response.text))
                    response.calls.append(event)
                    item = response.call_item(event)
                    call_indices = {"item_id": item["id"], "output_index": index}
                    send("response.output_item.added", output_index=index,
                         item=response.call_item(event, "in_progress", ""))
                    for offset in range(0, len(event.arguments), 128):
                        send("response.function_call_arguments.delta", **call_indices,
                             delta=event.arguments[offset:offset+128])
                    send("response.function_call_arguments.done", **call_indices,
                         arguments=event.arguments, name=event.name)
                    send("response.output_item.done", output_index=index, item=item)
                elif isinstance(event, Result):
                    status = "incomplete" if event.finish_reason == "length" else "completed"
                    final = response.object(status, event)
                    if not response.calls:
                        if not text_open:
                            start_text()
                        finish_text(status)
                    send(f"response.{status}", response=final)
                    return
                else:
                    self.wfile.write(b": waiting\n\n")
                    self.wfile.flush()
            raise RuntimeError("Worker ended without a generation result.")
        except (BrokenPipeError, ConnectionError, TimeoutError):
            return
        except Exception as exc:
            error = {"code": "server_error", "message": str(exc) if isinstance(exc, (InferenceError, ToolError)) else "Generation failed."}
            send("response.failed", response=response.object("failed", error=error))

    def send_completion(self, first, events, request):
        from itertools import chain
        text, calls, result = [], [], None
        for event in chain((first,), events):
            if self.server.stopping.is_set():
                return
            if isinstance(event, str):
                text.append(event)
            elif isinstance(event, ToolCall):
                calls.append(event.chat())
            elif isinstance(event, Result):
                result = event
        message = {"role": "assistant", "content": "".join(text) if text or not calls else None}
        if calls:
            message["tool_calls"] = calls
        self.json(200, dict(request, object="chat.completion", usage=usage(result),
                            choices=[{"index": 0, "message": message,
                                      "finish_reason": result.finish_reason}]))

    def send_stream(self, first, events, request, include_usage):
        from itertools import chain
        self.headers_for(200, "text/event-stream; charset=utf-8")

        def send(data):
            self.wfile.write(("data: " + (data if isinstance(data, str) else json.dumps(data)) + "\n\n").encode("utf-8"))
            self.wfile.flush()

        def chunk(delta, reason=None):
            return dict(request, object="chat.completion.chunk",
                        choices=[{"index": 0, "delta": delta, "finish_reason": reason}])

        send(chunk({"role": "assistant"}))
        call_index = 0
        try:
            for event in chain((first,), events):
                if self.server.stopping.is_set():
                    return
                if isinstance(event, str):
                    send(chunk({"content": event}))
                elif isinstance(event, ToolCall):
                    call = event.chat()
                    call["function"]["arguments"] = ""
                    send(chunk({"tool_calls": [dict(call, index=call_index)]}))
                    for offset in range(0, len(event.arguments), 128):
                        send(chunk({"tool_calls": [{"index": call_index, "function": {
                            "arguments": event.arguments[offset:offset+128]
                        }}]}))
                    call_index += 1
                elif isinstance(event, Result):
                    send(chunk({}, event.finish_reason))
                    if include_usage:
                        send(dict(request, object="chat.completion.chunk", choices=[], usage=usage(event)))
                else:
                    self.wfile.write(b": waiting\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionError, TimeoutError):
            return
        except Exception as exc:
            send({"error": {"message": str(exc) if isinstance(exc, (InferenceError, ToolError)) else "Generation failed."}})
        send("[DONE]")
