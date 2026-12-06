"""Qualify two models, two users, TLS, and accounting against real workers."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import socket
import ssl
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from infernik.gateway import Gateway
from infernik.server_state import ServerState
from infernik.transcripts import TranscriptPolicy


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def https_proxy(binary, work, listen, upstream):
    storage = (work / "certs").as_posix()
    config = work / "Caddyfile"
    config.write_text(f"""{{
    admin off
    skip_install_trust
    auto_https disable_redirects
    storage file_system "{storage}"
}}
https://127.0.0.1:{listen} {{
    bind 127.0.0.1
    tls internal
    reverse_proxy 127.0.0.1:{upstream}
}}
""", encoding="utf-8")
    with (work / "caddy.log").open("wb") as log:
        proxy = subprocess.Popen([str(binary), "run", "--config", str(config), "--adapter", "caddyfile"],
                                 stdout=log, stderr=subprocess.STDOUT)
        try:
            cert = work / "certs" / "pki" / "authorities" / "local" / "root.crt"
            origin = f"https://127.0.0.1:{listen}"
            deadline = monotonic() + 20
            while monotonic() < deadline and proxy.poll() is None:
                if cert.exists():
                    context = ssl.create_default_context(cafile=str(cert))
                    try:
                        with urlopen(origin + "/api/mode", context=context, timeout=2) as reply:
                            assert json.load(reply)["shared"]
                        break
                    except (OSError, URLError):
                        pass
                sleep(.2)
            else:
                raise RuntimeError((work / "caddy.log").read_text(encoding="utf-8"))
            yield origin, context
        finally:
            proxy.terminate()
            try:
                proxy.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proxy.kill()
                proxy.wait()


def qualify(origin, context, state, keys, chrome=None):
    from PIL import Image

    def request(route, key=None, payload=None):
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        return urlopen(Request(origin + route, headers=headers,
                               data=json.dumps(payload).encode() if payload is not None else None),
                       context=context, timeout=180)

    def expect_error(code, route, key=None, payload=None):
        try:
            with request(route, key, payload):
                raise AssertionError(f"Expected HTTP {code}.")
        except HTTPError as exc:
            with exc:
                assert exc.code == code, (exc.code, exc.read())

    deadline = monotonic() + 120
    while monotonic() < deadline:
        with request("/admin/deployments", keys["ops"]) as reply:
            workers = json.load(reply)["data"]
        assert not any(model["status"] == "failed" for model in workers), workers
        if workers and all(model["status"] == "ready" for model in workers):
            break
        sleep(.5)
    else:
        raise RuntimeError(f"Workers did not become ready: {workers}")
    expect_error(401, "/v1/models")
    expect_error(403, "/admin/usage", keys["alice"])
    with request("/v1/models", keys["alice"]) as reply:
        assert [item["id"] for item in json.load(reply)["data"]] == ["qwen"]
    expect_error(403, "/v1/responses", keys["alice"], {"model": "vision", "input": "denied fixture"})

    data = BytesIO()
    Image.new("RGB", (128, 128), "red").save(data, "PNG")
    image = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    vision_started = Event()

    def vision():
        payload = {"model": "vision", "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": image},
            {"type": "input_text", "text": "What color is this image?"}
        ]}], "stream": True, "max_output_tokens": 16}
        result = None
        with request("/v1/responses", keys["bob"], payload) as reply:
            for line in reply:
                if line.startswith(b"data: "):
                    event = json.loads(line[6:])
                    if event["type"] == "response.created":
                        vision_started.set()
                    if event["type"] == "response.completed":
                        result = event["response"]
        assert result and "red" in result["output"][0]["content"][0]["text"].lower(), result
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(vision)
        assert vision_started.wait(30), "Caddy did not forward the opening SSE event."
        assert not pending.done(), "The vision worker completed before starting the text request."
        with request("/v1/chat/completions", keys["alice"], {"model": "qwen", "max_tokens": 64, "messages": [
            {"role": "user", "content": "What is two plus two? Reply with the number only."}
        ]}) as reply:
            chat = json.load(reply)
        assert "4" in chat["choices"][0]["message"]["content"]
        response = pending.result()

    with request("/admin/usage", keys["ops"]) as reply:
        report = json.load(reply)["data"]
    assert {(row["principal"], row["model"], row["status"]) for row in report} == {
        ("alice", "qwen", "ok"), ("alice", "vision", "denied"), ("bob", "vision", "ok")
    }, report
    assert sum(row["completion_tokens"] or 0 for row in report) == (
        chat["usage"]["completion_tokens"] + response["usage"]["output_tokens"])
    transcript = state.home / "logs" / "conversations" / "chat.jsonl"
    rows = [json.loads(line) for line in transcript.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4 and {row["principal"] for row in rows} == {"alice", "bob"}
    assert image in transcript.read_text(encoding="utf-8")
    assert all(key not in transcript.read_text(encoding="utf-8") for key in keys.values())
    if chrome:
        from playwright.sync_api import expect, sync_playwright
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=str(chrome))
            # urllib above verifies the Caddy certificate against the ephemeral CA.
            # Browser smoke avoids installing that CA into the machine's trust store.
            page = browser.new_page(ignore_https_errors=True)
            page.goto(origin)
            expect(page.get_by_text("This server records prompts", exact=False)).to_be_visible()
            page.get_by_label("Server access key").fill(keys["alice"])
            page.get_by_role("button", name="Connect").click()
            expect(page.locator("#model")).to_contain_text("qwen")
            assert page.locator("#model-select option").count() == 1
            page.get_by_role("button", name="Sign out").click()
            expect(page.get_by_label("Server access key")).to_be_visible()
            browser.close()
    state.revoke("bob")
    expect_error(401, "/v1/models", keys["bob"])
    print("Verified: grants, denied dispatch, two overlapping CPU models, text and image streaming, "
          "token accounting, transcript attribution, and key revocation.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--qwen", type=Path, required=True)
    cli.add_argument("--vision", type=Path, required=True)
    cli.add_argument("--vision-mmproj", type=Path)
    cli.add_argument("--llama-server", type=Path)
    cli.add_argument("--vision-device", default="cpu")
    cli.add_argument("--caddy", type=Path)
    cli.add_argument("--chrome", type=Path)
    args = cli.parse_args()
    with TemporaryDirectory() as temp:
        work = Path(temp).resolve()
        state = ServerState(work / "server")
        if args.llama_server:
            state.store.configure({"llama_server": str(args.llama_server.resolve(strict=True))})
        for alias, path, task in (("qwen", args.qwen, "text"), ("vision", args.vision, "vision")):
            state.store.register(alias, path, task, args.vision_mmproj if alias == "vision" else None)
            state.deploy(alias, "cpu" if alias == "qwen" else args.vision_device, 4 if alias == "qwen" else 8)
        keys = {name: state.issue(name, admin=name == "ops") for name in ("alice", "bob", "ops")}
        state.grant("alice", "qwen")
        state.grant("bob", "vision")
        proxy = port() if args.caddy else None
        with Gateway(0, state, TranscriptPolicy(), public_origin=f"https://127.0.0.1:{proxy}" if proxy else None) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                if args.caddy:
                    with https_proxy(args.caddy.resolve(strict=True), work, proxy, server.server_port) as (origin, context):
                        qualify(origin, context, state, keys, args.chrome)
                    print("Verified Caddy HTTPS with its internal CA and progressive SSE delivery.")
                else:
                    qualify(f"http://127.0.0.1:{server.server_port}", None, state, keys, args.chrome)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
