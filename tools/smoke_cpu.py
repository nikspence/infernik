"""Run authenticated text inference against one real local CPU checkpoint."""
import argparse
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from infernik.gateway import Gateway
from infernik.server_state import ServerState
from infernik.transcripts import TranscriptPolicy
from smoke_systemone import listening


def smoke(checkpoint):
    import psutil
    import torch
    import transformers

    print(f"{platform.platform()} | Python {platform.python_version()} | "
          f"PyTorch {torch.__version__} | Transformers {transformers.__version__}", flush=True)
    with TemporaryDirectory(prefix="infernik-smoke-") as directory:
        state = ServerState(Path(directory))
        state.store.register("qwen", checkpoint)
        state.deploy("qwen", "cpu", 2)
        key = state.issue("smoke")
        state.grant("smoke", "qwen")
        with Gateway(0, state, TranscriptPolicy()) as server, listening(server):
            worker = psutil.Process(server.workers["qwen"].process.pid)
            base = f"http://127.0.0.1:{server.server_port}"

            def fetch(route, *, authenticated=True, payload=None):
                headers = {"Content-Type": "application/json"}
                if authenticated:
                    headers["Authorization"] = f"Bearer {key}"
                request = Request(base + route, headers=headers,
                                  data=json.dumps(payload).encode() if payload is not None else None)
                with urlopen(request, timeout=90) as reply:
                    return json.load(reply)

            deadline = monotonic() + 120
            while monotonic() < deadline:
                model, = fetch("/v1/models")["data"]
                assert model["id"] == "qwen", model
                if model["status"] == "ready":
                    break
                if model["status"] == "failed":
                    raise RuntimeError(server.workers["qwen"].snapshot())
                sleep(.5)
            else:
                raise RuntimeError("CPU worker did not become ready.")

            payload = {"model": "qwen", "input": "What is two plus two? Reply with the number only.",
                       "max_output_tokens": 16}
            try:
                fetch("/v1/responses", authenticated=False, payload=payload)
            except HTTPError as exc:
                with exc:
                    assert exc.code == 401, exc.code
            else:
                raise AssertionError("Unauthenticated inference was accepted.")
            result = fetch("/v1/responses", payload=payload)
            assert result["status"] == "completed", result
            answer = result["output"][0]["content"][0]["text"]
            assert answer.strip().removesuffix(".") == "4", result
            assert result["usage"]["output_tokens"] > 0, result
            print(f"Authenticated CPU inference returned {answer.strip()!r}.", flush=True)

        assert not worker.is_running(), "Worker process survived gateway shutdown."
        telemetry = state.home / "logs" / "inference.jsonl"
        events = [json.loads(line) for line in telemetry.read_text(encoding="utf-8").splitlines()]
        assert any(row["event"] == "model_stopped" for row in events), "Worker did not stop cleanly."
        print("Worker exited cleanly.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    smoke(parser.parse_args().checkpoint)
