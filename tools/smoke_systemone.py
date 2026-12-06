"""Exercise native Jev decisions through the authenticated Infernik gateway."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from infernik.gateway import Gateway
from infernik.server_state import ServerState
from infernik.transcripts import TranscriptPolicy


@contextmanager
def listening(server):
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        yield
    finally:
        server.shutdown()
        thread.join()


def smoke(args):
    from PIL import Image

    with TemporaryDirectory() as temp:
        home = Path(temp)
        state = ServerState(home / "server")
        state.store.register("jev", args.model, "vision", projector=args.mmproj,
                             decision_profile=args.decision_profile)
        state.deploy("jev", args.device, 4)
        allowed = state.issue("allowed")
        denied = state.issue("denied")
        state.grant("allowed", "jev")
        with Gateway(0, state, TranscriptPolicy()) as server, listening(server):
            url = f"http://127.0.0.1:{server.server_port}"

            def fetch(route, key, payload=None):
                headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
                with urlopen(Request(url + route, headers=headers,
                                     data=json.dumps(payload).encode() if payload is not None else None), timeout=60) as res:
                    return json.load(res)

            deadline = monotonic() + 90
            while monotonic() < deadline:
                model = fetch("/v1/models", allowed)["data"][0]
                if model["status"] == "ready":
                    break
                if model["status"] == "failed":
                    raise AssertionError("Jev failed to load.")
                sleep(.5)
            else:
                raise AssertionError("Jev did not become ready.")
            assert model["capabilities"]["system_one"]
            for color in ("red", "blue"):
                import base64
                image = home / f"{color}.png"
                Image.new("RGB", (128, 128), color).save(image)
                payload = {"model": "jev", "state": "Determine the color from the attached image.",
                           "images": [base64.b64encode(image.read_bytes()).decode()],
                           "questions": {"color": {"type": "choice", "instructions": "What color is the attached image?",
                                                   "criteria": {"red": "A solid red color", "blue": "A solid blue color"}}}}
                if args.decision_profile:
                    payload["questions"].update(
                        match={"type": "noul", "instructions": "Is the attached image solid red?",
                               "criteria": {"true": "It is red.", "false": "It is not red."}},
                        shade={"type": "score", "instructions": "Where does the color fall on this scale?",
                               "criteria": ["Solid red", "Solid green", "Solid blue"]},
                    )
                if color == "red":
                    try:
                        fetch("/v1/systemone", denied, payload)
                        raise AssertionError("Unauthorized decision was accepted.")
                    except HTTPError as exc:
                        with exc:
                            assert exc.code == 403
                answer = fetch("/v1/systemone", allowed, payload)
                choice = answer["answers"]["color"]["choice"]
                assert choice == color and answer["usage"]["output_tokens"] == 0, answer
                if args.decision_profile:
                    noul = answer["answers"]["match"]["noul"]
                    score = answer["answers"]["shade"]["score"]
                    assert (noul > .5 and score < 1) if color == "red" else (noul < .5 and score > 1), answer
                    print(f"{color}: red probability {noul:.3f}, red-to-blue score {score:.3f}")
                print(f"{color}: {choice}, {answer['usage']['input_tokens']} input tokens, 0 output tokens")
        assert [(row["principal"], row["status"], row["completion_tokens"]) for row in state.report()] == [
            ("allowed", "ok", 0), ("denied", "denied", None)]
        log = (state.home / "logs" / "conversations" / "chat.jsonl").read_text(encoding="utf-8")
        assert "decision_reply" in log and '"principal":"allowed"' in log and '"principal":"denied"' not in log


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--mmproj", type=Path)
    cli.add_argument("--llama-server", type=Path)
    cli.add_argument("--decision-profile")
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    if args.llama_server:
        os.environ["INFERNIK_LLAMA_SERVER"] = str(args.llama_server.resolve(strict=True))
    smoke(args)
