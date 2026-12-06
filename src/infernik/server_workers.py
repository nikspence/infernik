"""Private child workers. Model state and GPU visibility are per deployment."""
from contextlib import closing
import multiprocessing
import os
from threading import Lock
from time import monotonic

from .runtime import InferenceError
from .session import open_session
from .store import Store
from .systemone import DecisionUnavailable
from .tool_calls import ToolError


def worker_main(channel, cancel, home, deployment, policy):
    device = deployment.device
    gpu_count = None
    if device.startswith("cuda:"):
        selected = device.removeprefix("cuda:")
        os.environ["CUDA_VISIBLE_DEVICES"] = selected
        gpu_count = len(selected.split(","))
        device = "cuda"
    try:
        with open_session(Store(home), deployment.model, device, policy, threads=deployment.threads,
                          gpu_count=gpu_count) as session:
            channel.send(("ready", {"tool_calling": session.tool_capable, "revision": session.model.revision,
                                    "system_one": session.system_one_capable}))
            while True:
                request = channel.recv()
                if request is None:
                    break
                try:
                    operation = request.pop("operation", "stream")
                    method = session.decision_events if operation == "decision" else session.stream
                    with closing(method(**request, cancel_event=cancel)) as events:
                        for event in events:
                            if event is not None:
                                channel.send(("event", event))
                except DecisionUnavailable as exc:
                    channel.send(("unsupported", str(exc)))
                except (InferenceError, ToolError) as exc:
                    channel.send(("invalid", str(exc)))
                except Exception as exc:
                    channel.send(("error", type(exc).__name__))
                finally:
                    channel.send(("done", None))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            channel.send(("failed", str(exc) if isinstance(exc, InferenceError) else type(exc).__name__))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        channel.close()


class WorkerUnavailable(InferenceError):
    pass


class WorkerBusy(InferenceError):
    pass


class PrivateWorker:
    def __init__(self, home, deployment, policy, *, target=worker_main):
        ctx = multiprocessing.get_context("spawn")
        self.channel, child = ctx.Pipe()
        self.cancel = ctx.Event()
        self.deployment = deployment
        self.gate = Lock()
        self.info = {}
        self.status = "loading"
        self.error = None
        self.process = ctx.Process(target=target, args=(child, self.cancel, home, deployment, policy),
                                   name=f"infernik-{deployment.model}", daemon=True)
        try:
            self.process.start()
        finally:
            child.close()

    def _update(self):
        if self.status == "loading" and self.channel.poll():
            try:
                kind, value = self.channel.recv()
                if kind == "ready":
                    self.status, self.info = "ready", value
                else:
                    self.status, self.error = "failed", value
            except EOFError:
                self.status, self.error = "failed", "Worker exited before becoming ready."
        if self.status in {"loading", "ready"} and not self.process.is_alive():
            self.status, self.error = "failed", f"Worker exited with code {self.process.exitcode}."

    def snapshot(self):
        if self.gate.acquire(blocking=False):
            try:
                self._update()
                return {"status": self.status, "error": self.error, **self.info}
            finally:
                self.gate.release()
        return {"status": "busy", **self.info}

    def stream(self, **request):
        if not self.gate.acquire(blocking=False):
            raise WorkerBusy("This model is already generating a reply.")
        sent = complete = False
        try:
            self._update()
            if self.status != "ready":
                raise WorkerUnavailable(f"Model worker is {self.status}.")
            self.cancel.clear()
            self.channel.send(request)
            sent = True
            while True:
                if not self.channel.poll(0.5):
                    if not self.process.is_alive():
                        raise WorkerUnavailable("Model worker exited during generation.")
                    yield None
                    continue
                kind, value = self.channel.recv()
                if kind == "event":
                    yield value
                elif kind == "done":
                    complete = True
                    return
                elif kind == "invalid":
                    raise InferenceError(value)
                elif kind == "unsupported":
                    raise DecisionUnavailable(value)
                else:
                    raise WorkerUnavailable("Model worker could not complete generation.")
        except (EOFError, BrokenPipeError) as exc:
            raise WorkerUnavailable("Model worker disconnected.") from exc
        finally:
            try:
                if sent and not complete:
                    self.cancel.set()
                    deadline = monotonic() + 15
                    try:
                        while monotonic() < deadline and self.process.is_alive():
                            if self.channel.poll(0.25) and self.channel.recv()[0] == "done":
                                complete = True
                                break
                    except (OSError, EOFError):
                        pass
                    if not complete and self.process.is_alive():
                        self.process.terminate()
                        self.status, self.error = "failed", "Worker did not stop within the cancellation window."
            finally:
                self.gate.release()

    def close(self):
        self.cancel.set()
        with self.gate:
            if self.process.is_alive():
                try:
                    self.channel.send(None)
                except (OSError, EOFError):
                    pass
                self.process.join(5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(5)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(5)
            self.channel.close()
            self.process.close()
