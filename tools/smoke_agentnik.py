"""Exercise Infernik with Agentnik's real adapters and local calculator."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from infernik.http import LocalServer
from infernik.runtime import TransformersWorker
from infernik.session import Session
from infernik.store import Installation, ModelSpec
from infernik.telemetry import Telemetry


def round_trip(url, protocol):
    from agentnik import compat_tools, responses_tools
    from agentnik.tools import Registry, Runtime

    registry = Registry(None, None, local_tools=True, web_tools=False)
    definition = registry.definitions["calculate"]
    runtime = Runtime()
    connection = {"url": url, "protocol": protocol, "model": "qwen"}
    prompt = {"role": "user", "content": "Use the calculate tool to evaluate 137*263+19. "
                                           "Do not calculate it yourself. Reply with the exact number returned."}
    body = {"model": "qwen", "stream": True}
    state = {}
    ignore_update = lambda *_: None
    if protocol == "responses":
        body.update(input=[prompt], max_output_tokens=128, store=False,
                    include=["reasoning.encrypted_content"], tools=responses_tools.wire_tools([definition]))
        adapter = responses_tools
    else:
        body.update(messages=[prompt], max_tokens=128, stream_options={"include_usage": True},
                    tools=compat_tools.wire_tools([definition], protocol))
        adapter = compat_tools

    output, calls = adapter.request(connection, body, runtime, ignore_update, state)
    call, = calls
    assert call.name == "calculate", call.name
    tool_result = registry.execute(call, runtime)
    assert not tool_result.error and tool_result.call_id == call.id
    result = json.dumps(tool_result.wire())
    assert "36050" in result, result

    if protocol == "responses":
        body["input"] += [*output, {"type": "function_call_output", "call_id": call.id, "output": result}]
    else:
        body["messages"] += [output, {"role": "tool", "tool_call_id": call.id, "content": result}]
    _, followup = adapter.request(connection, body, runtime, ignore_update, state)
    assert not followup and "36050" in state["text"].replace(",", ""), state
    print(f"{protocol}: Agentnik executed {call.name}; model reply: {state['text'].strip()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agentnik", required=True, type=Path, help="Path to the Python Agentnik source checkout.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Local Qwen2.5-Instruct snapshot.")
    args = parser.parse_args()
    sys.path.insert(0, str(args.agentnik.resolve()))
    import torch
    torch.set_num_threads(4)

    path = args.checkpoint.resolve(strict=True)
    spec = ModelSpec("qwen", "local", str(path), "compatibility-smoke")
    installation = Installation(spec, path, {}, "override")
    with TemporaryDirectory() as temp:
        worker = TransformersWorker(installation, "cpu")
        assert worker.tool_capable, "Checkpoint has no supported tool template."
        session = Session(installation, worker, Telemetry(Path(temp) / "inference.jsonl"))
        with LocalServer(0, session) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                for protocol in ("chat", "responses"):
                    round_trip(f"http://127.0.0.1:{server.server_port}/v1", protocol)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
