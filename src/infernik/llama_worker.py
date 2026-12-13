"""Private llama.cpp process and normalized streaming events for GGUF models."""
import http.client
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
import re
import secrets
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, perf_counter, sleep

from .runtime import InferenceError, Result, parse_messages
from .gguf_options import INTEGER_SAMPLING, SAMPLING, decode as gguf_options
from .systemone import DecisionUnavailable, validate_answers
from .tool_calls import ToolError, load_object, validated_call


END = object()
MAX_EVENT = 256 * 1024


class Connection(http.client.HTTPConnection):
    def connect(self):
        super().connect()
        self.connected_socket = self.sock

    def interrupt(self):
        sock = getattr(self, "connected_socket", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def completion_events(events, tools, started):
    """Translate llama.cpp's streamed Chat Completions to the shared worker contract."""
    fragments, finish, first, counts, ended = {}, None, None, (None, None), False
    for payload in events:
        if payload is END:
            ended = True
            break
        if payload is None:
            yield None
            continue
        if payload.get("error"):
            raise InferenceError("llama-server could not complete generation.")
        usage = payload.get("usage")
        if isinstance(usage, dict):
            counts = tuple(value if type(value) is int and value >= 0 else None
                           for value in (usage.get("prompt_tokens"), usage.get("completion_tokens")))
        for choice in payload.get("choices", []):
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if content or delta.get("reasoning_content") or delta.get("tool_calls"):
                if first is None:
                    first = (perf_counter() - started) * 1000
            if content:
                if not isinstance(content, str):
                    raise InferenceError("llama-server sent invalid text.")
                yield content
            for fragment in delta.get("tool_calls") or []:
                index = fragment.get("index")
                if type(index) is not int or not 0 <= index < 16 or not tools or not tools.enabled:
                    raise ToolError("llama-server sent an unexpected tool call.")
                existing = fragments.setdefault(index, ["", ""])
                function = fragment.get("function") or {}
                for slot, key in enumerate(("name", "arguments")):
                    value = function.get(key)
                    if value is not None:
                        if not isinstance(value, str):
                            raise ToolError("Invalid llama-server function fragment.")
                        existing[slot] += value
                        if len(existing[slot]) > (64 if slot == 0 else 65536):
                            raise ToolError("llama-server function fragment exceeds its limit.")
            reason = choice.get("finish_reason")
            if reason is not None:
                finish = reason
    if not ended or finish not in ("stop", "length", "tool_calls"):
        raise InferenceError("llama-server disconnected or returned no complete generation result.")
    if fragments and finish != "tool_calls":
        raise ToolError("llama-server did not finish its tool call.")
    if finish == "tool_calls":
        if not fragments or (not tools.parallel and len(fragments) != 1):
            raise ToolError("llama-server returned an invalid number of tool calls.")
        # Validate the entire batch before releasing any call to the client.
        calls = [validated_call(tools, name, load_object(args)) for _, (name, args) in sorted(fragments.items())]
        yield from calls
    elif tools and tools.choice == "required":
        raise ToolError("llama-server did not produce the required tool call.")
    yield Result(*counts, first, (perf_counter() - started) * 1000, finish)


def device_args(device, gpu_count):
    if device == "cpu":
        return ["--device", "none", "--gpu-layers", "0", "--no-mmproj-offload"]
    if device == "cuda":
        devices = ",".join(f"CUDA{index}" for index in range(gpu_count or 1))
        return ["--device", devices, "--gpu-layers", "all", "--fit", "off"]
    if device == "mps":
        return ["--device", "Metal", "--gpu-layers", "all", "--fit", "off"]
    if device == "auto":
        return ["--gpu-layers", "auto"]
    raise InferenceError("Unsupported llama.cpp device selection.")


def model_args(spec, path, options, device, gpu_count):
    args = device_args(device, gpu_count)
    if device != "cpu" and "gpu_layers" in options:
        args[args.index("--gpu-layers") + 1] = str(options["gpu_layers"])
    if spec.projector:
        args.extend(("--mmproj", str(path / spec.projector)))
    mode = options.get("speculative", "none")
    flash = options.get("flash_attention", "on" if mode == "dspark" else None)
    if flash is not None:
        args.extend(("--flash-attn", flash))
    if mode != "none":
        args.extend(("--spec-type", "draft-" + mode, "--log-verbosity", "4"))
        if mode == "dspark":
            args.extend(("--model-draft", str(path / spec.draft)))
            if device == "cpu":
                args.extend(("--spec-draft-device", "none", "--spec-draft-ngl", "0"))
        if "draft_max" in options:
            args.extend(("--spec-draft-n-max", str(options["draft_max"])))
    return args


def check_speculative_support(help_text, mode, args):
    required = {"--spec-type", "--log-verbosity", "draft-" + mode}
    required.update(flag for flag in ("--model-draft", "--spec-draft-device", "--spec-draft-ngl",
                                      "--spec-draft-n-max", "--flash-attn") if flag in args)
    if any(option not in help_text for option in required):
        raise InferenceError(f"This llama-server build does not advertise the required {mode} draft options.")


def server_command(binary, env):
    command = [str(binary)]
    if Path(binary).name.lower() in {"llama", "llama.exe"}:
        command.append("serve")
        if os.name == "nt":
            # Some standalone CUDA builds rely on cuBLAS already installed with torch.
            # Keep system libraries first and only change the child process environment.
            from importlib.util import find_spec
            torch = find_spec("torch")
            if torch and torch.origin:
                lib = Path(torch.origin).parent / "lib"
                if lib.is_dir():
                    env["PATH"] = os.pathsep.join(filter(None, (env.get("PATH"), str(lib))))
    return command


class LlamaWorker:
    native_tool_calls = True

    def __init__(self, installation, home, settings, device="auto", *, threads=None, gpu_count=None):
        configured = os.environ.get("INFERNIK_LLAMA_SERVER") or settings.llama_server
        binary = Path(configured).expanduser().resolve() if configured else shutil.which("llama-server")
        if not binary or not Path(binary).is_file():
            raise InferenceError("Set INFERNIK_LLAMA_SERVER or llama_server in Settings to a llama-server executable.")
        self.model = installation.spec
        self.device = device
        self.tool_capable = False
        self.guard = None
        options = gguf_options(self.model.gguf_options)
        self.sampling = {key: value for key, value in options.items()
                         if key in SAMPLING or key in INTEGER_SAMPLING or key == "stop"}
        context = options.get("context", settings.gguf_context)
        self.context = context
        extra = model_args(self.model, installation.path, options, device, gpu_count)
        mode = options.get("speculative", "none")
        env = {key: value for key, value in os.environ.items()
               if not key.upper().startswith(("LLAMA_", "GGML_RPC_", "MTMD_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))}
        command = server_command(binary, env)
        if mode != "none":
            try:
                probe = subprocess.run([*command, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       env=env, timeout=15, check=True,
                                       **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}))
            except (OSError, subprocess.SubprocessError) as exc:
                raise InferenceError("Could not inspect llama-server draft support.") from exc
            check_speculative_support(probe.stdout.decode("utf-8", errors="replace"), mode, extra)
        run = home / "workers"
        run.mkdir(mode=0o700, exist_ok=True)
        self.workspace = TemporaryDirectory(prefix="llama-", dir=run)
        work = Path(self.workspace.name)
        self.log = work / "backend.log"
        self.key = secrets.token_urlsafe(32)
        self.key_file = work / "key"
        fd = os.open(self.key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as output:
            output.write(self.key + "\n")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        args = [*command, "--model", str(installation.path / self.model.entrypoint),
                "--host", "127.0.0.1", "--port", str(self.port), "--api-key-file", str(self.key_file),
                "--ctx-size", str(context), "--alias", self.model.alias, "--parallel", "1",
                "--offline", "--no-webui", "--no-slots", "--no-cache-prompt", "--jinja",
                "--threads", str(threads or options.get("threads") or min(8, os.cpu_count() or 1)), *extra]
        try:
            self.guard = subprocess.Popen([sys.executable, "-m", "infernik.gguf_guard", str(self.log), *args],
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                          env=env, **({"creationflags": subprocess.CREATE_NO_WINDOW}
                                                     if os.name == "nt" else {"start_new_session": True}))
            pid = self.guard.stdout.readline(64)
            if not pid.strip().isdigit():
                raise InferenceError("Could not launch llama-server. Check the executable and its dependencies.")
            self.pid = int(pid)
            self.guard.stdout.close()
            props = self._ready()
            if mode != "none":
                with self.log.open("rb") as log:
                    startup = log.read(4 * 1024 * 1024)
                if b"speculative decoding context initialized" not in startup:
                    raise InferenceError(f"llama-server did not confirm activation of {mode} speculative decoding.")
            self.build_info = props.get("build_info")
            self.tool_capable = bool(props.get("chat_template_caps", {}).get("supports_tool_calls")
                                     and props.get("chat_template_caps", {}).get("supports_tools"))
            self.parallel_tools = bool(props.get("chat_template_caps", {}).get("supports_parallel_tool_calls"))
            if self.model.task == "vision" and props.get("modalities", {}).get("vision") is not True:
                raise InferenceError("llama-server did not activate vision for this model and projector.")
            self.system_one_capable = self._probe_system_one()
        except BaseException:
            self.close()
            raise

    def _probe_system_one(self):
        # The current llama-server does not advertise this capability in /props.
        probe = {"model": self.model.alias, "state": "The light is green.",
                 "questions": {"probe": {"type": "noul", "instructions": "Is the light green?"}}}
        try:
            self._decision(probe, timeout=6)
            return True
        except InferenceError:
            return False

    def _decision(self, body, timeout=60):
        conn = Connection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("POST", "/v1/systemone", body=json.dumps(body, allow_nan=False).encode(),
                         headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
            with conn.getresponse() as response:
                if response.status in (404, 405, 501):
                    raise DecisionUnavailable("This llama-server model or input modality does not support System One.")
                if response.status != 200:
                    raise InferenceError(f"llama-server rejected the System One request (HTTP {response.status}).")
                data = response.read(2 * 1024 * 1024 + 1)
                if len(data) > 2 * 1024 * 1024:
                    raise InferenceError("System One backend response is too large.")
                return validate_answers(json.loads(data), body["questions"])
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise InferenceError("llama-server disconnected, timed out, or returned invalid decision JSON.") from exc
        finally:
            conn.close()

    def decide(self, body):
        return self._decision(body)

    def _ready(self):
        deadline = monotonic() + 120
        while monotonic() < deadline:
            if self.guard.poll() is not None or self._log_reports_failure():
                raise InferenceError("llama-server did not load the GGUF. Verify the architecture, projector, device, and memory.")
            conn = Connection("127.0.0.1", self.port, timeout=1)
            try:
                conn.request("GET", "/props", headers={"Authorization": "Bearer " + self.key})
                with conn.getresponse() as response:
                    if response.status == 200:
                        value = json.loads(response.read(MAX_EVENT))
                        if value.get("model_alias") == self.model.alias:
                            return value
            except (OSError, http.client.HTTPException, ValueError):
                pass
            finally:
                conn.close()
            sleep(.25)
        raise InferenceError("llama-server was not ready after 120 seconds.")

    def _log_reports_failure(self):
        try:
            with self.log.open("rb") as data:
                data.seek(max(0, self.log.stat().st_size - 8192))
                tail = data.read().lower()
                return any(marker in tail for marker in (b"exiting due to model loading error", b"failed to load model",
                                                         b"error: invalid argument", b"error while parsing argument",
                                                         b"error: invalid device"))
        except OSError:
            return False

    def resources(self):
        import psutil
        try:
            proc = psutil.Process(self.pid)
            cpu = proc.cpu_times()
            return {"rss_bytes": proc.memory_info().rss, "cpu_seconds": cpu.user + cpu.system,
                    "backend": "gguf", "build": self.build_info}
        except psutil.Error:
            return {"rss_bytes": None, "cpu_seconds": None, "backend": "gguf", "build": self.build_info}

    def close(self):
        if self.guard is not None:
            if self.guard.stdin and not self.guard.stdin.closed:
                self.guard.stdin.close()
            try:
                self.guard.wait(10)
            except subprocess.TimeoutExpired:
                import psutil
                try:
                    psutil.Process(self.pid).kill()
                except (psutil.Error, AttributeError):
                    pass
                self.guard.kill()
                self.guard.wait()
            if self.guard.stdout and not self.guard.stdout.closed:
                self.guard.stdout.close()
        self.workspace.cleanup()

    def stream(self, messages, max_tokens, cancel, *, tools=None):
        # Validate URLs and message shapes before passing them to the native process.
        parse_messages(messages, self.model.task == "vision", tools is not None)
        body = {"model": self.model.alias, "messages": messages, "max_tokens": max_tokens,
                "stream": True, "stream_options": {"include_usage": True}, "temperature": 0,
                "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}, **self.sampling}
        if tools is not None:
            body["parallel_tool_calls"] = tools.parallel and self.parallel_tools
            if tools.enabled:
                body["tools"] = tools.template_tools
                body["tool_choice"] = ({"type": "function", "function": {"name": tools.required_name}}
                                       if tools.required_name else tools.choice)
        content = json.dumps(body, allow_nan=False).encode()
        conn = Connection("127.0.0.1", self.port, timeout=120)
        queue, stopped = Queue(maxsize=16), Event()
        started = perf_counter()

        def enqueue(item):
            while not stopped.is_set() and not cancel.is_set():
                try:
                    queue.put(item, timeout=.2)
                    return True
                except Full:
                    continue
            return False

        def reader():
            try:
                conn.request("POST", "/v1/chat/completions", body=content,
                             headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
                with conn.getresponse() as response:
                    if response.status != 200:
                        error = json.loads(response.read(MAX_EVENT))
                        info = error.get("error", {})
                        message = info.get("message", "") if isinstance(info, dict) else ""
                        if "context" in message.lower():
                            raise InferenceError("GGUF request exceeds the context budget. Shorten the input or increase gguf_context.")
                        raise InferenceError(f"llama-server rejected the request (HTTP {response.status}).")
                    while not stopped.is_set() and not cancel.is_set():
                        line = response.readline(MAX_EVENT + 1)
                        if not line:
                            break
                        if len(line) > MAX_EVENT:
                            raise InferenceError("llama-server response event exceeded its limit.")
                        if not line.startswith(b"data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == b"[DONE]":
                            enqueue(END)
                            return
                        event = json.loads(payload)
                        if not isinstance(event, dict):
                            raise InferenceError("Invalid llama-server event.")
                        if not enqueue(event):
                            return
                enqueue(InferenceError("llama-server disconnected before completion."))
            except InferenceError as exc:
                enqueue(exc)
            except (ValueError, OSError, http.client.HTTPException):
                enqueue(InferenceError("llama-server timed out, disconnected, or returned invalid data."))
            finally:
                conn.close()

        def incoming():
            while not cancel.is_set():
                try:
                    item = queue.get(timeout=.5)
                except Empty:
                    yield None
                    continue
                if isinstance(item, Exception):
                    raise item
                yield item
                if item is END:
                    return
            yield END

        thread = Thread(target=reader, daemon=True, name="infernik-llama-stream")
        thread.start()
        try:
            try:
                yield from completion_events(incoming(), tools, started)
            except InferenceError:
                if not cancel.is_set():
                    raise
                yield Result(None, None, None, (perf_counter() - started) * 1000, "cancelled")
        finally:
            stopped.set()
            conn.interrupt()
            thread.join(3)
