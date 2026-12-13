# Infernik Server alpha

Infernik Server runs an authenticated gateway and one private process per deployed model. It supports the browser chat, Chat Completions and stateless Responses over the same interface. It is a single-host alpha, not a hardened public hosting service.

## Validated deployments

CPU is the best-tested gateway configuration. On Windows 11 x64, PyTorch 2.15.0 CPU and Transformers 5.26.0 served Qwen text and SmolVLM vision concurrently behind Caddy HTTPS. A separate Windows CPU run combined Transformers and GGUF workers. Ubuntu 24.04 x64 and macOS 15 ARM64 passed authenticated Qwen text inference on CPU.

An authenticated Jev Vision GGUF worker passed System One image decisions on an RTX 3050. The [RTX 4070 tests](PLAN.md#windows-rtx-4070-validation) used the personal API with Python 3.15, CUDA 13.4 and the unified llama.cpp CLI. See the [runtime matrix](README.md#validated-configurations) for PyTorch, Transformers and ROCm versions. Validate the selected model and device behind the gateway before deployment. Concurrent GPU workers, ROCm gateway placement, MPS and multi-GPU sharding remain unqualified.

## Start locally

Use an account dedicated to operating Infernik. Local terminal commands run with that account's filesystem access and have administrative authority. The default server directory is `~/.infernik-server`, separate from personal Infernik. On a machine with a small system drive, use a larger drive for the server directory and checkpoints. Set `INFERNIK_SERVER_HOME` for server commands or pass `--home` before the command as shown below.

```shell
infernik --home SERVER_DIR register CHECKPOINT_DIR --name qwen
infernik --home SERVER_DIR server deploy qwen --device cpu --threads 4
infernik --home SERVER_DIR server add-user alice
infernik --home SERVER_DIR server grant alice qwen
infernik --home SERVER_DIR server serve
```

Provide Alice with the bearer key printed by `add-user`. It is shown only once. Open `http://127.0.0.1:8090/` and enter the key, or set the client base URL to `http://127.0.0.1:8090/v1` and use that key as its API credential. The browser retains it only in the active page. The gateway filters model discovery and rejects unauthorized inference before dispatch. Tool execution stays with the client.

Use `server add-user ops --admin` for an identity that can use all deployed models and read `/admin/usage`, `/admin/deployments`, `/admin/principals`, and `/admin/audit`. These endpoints are read-only. Use the operator terminal for model storage, deployment, grants, key rotation, or revocation. The same `--home SERVER_DIR` works with personal model-management commands such as `pull`, `import`, `move`, and `storage`. Stop workers before moving their files. Deployment changes take effect at the next server start. Changes to grants and bearer keys take effect on new requests immediately.

## Placement and accounting

For Transformers System One deployments, register the checkpoint with `--decision-profile jev-vision` or a custom TOML profile. Use the same server directory for registration and deployment. Restart the server after changing a profile. Both GGUF and Transformers decisions use `POST /v1/systemone` with the usual model grants, usage accounting, and conversation logging. See [System One decisions](README.md#system-one-decisions).

Configure more aliases with `server deploy` to run models concurrently. Each worker takes one request at a time and each principal has a configurable concurrency limit (`server serve --per-user 2` by default). Busy requests return HTTP 429. The operator can select `cpu`, `mps`, an explicit CUDA device such as `cuda:0`, or a CUDA group such as `cuda:0,1`. Group placement requires the runtime to shard across all selected GPUs without CPU or disk offload. An unsupported assignment leaves that worker unavailable.

The gateway can serve a local GGUF alongside Transformers checkpoints. Install `infernik[gguf]` for GGUF-only deployments or `infernik[gguf,runtime]` for both. Register the GGUF in the server directory, using an explicit `--mmproj` for a vision model, and deploy it as you would any other alias. Point the server service at `llama-server` with `INFERNIK_LLAMA_SERVER` or the server's `llama_server` setting. Starting with Infernik 0.2.2, the service can also point to the unified llama.cpp 1.1.1 executable (`llama` or `llama.exe`). The worker supplies the `serve` argument. Each GGUF worker launches a private, independently authenticated loopback instance. User API keys are checked by Infernik and are never sent to llama.cpp. GGUF and Transformers requests share the same grants, logs, and usage reports.

`server usage` or `/admin/usage` summarizes requests by user, model, revision, and outcome. Missing token counts stay unknown. Metrics are separate from conversation logs. The server **records prompts, image attachments, replies, and tool calls by default**, including the authenticated principal. The logs are unencrypted on disk. Protect the server directory and inform users before granting access. Use `server serve --no-log-conversations` to disable future recording, or set `--log-max-mib`, `--log-retention-days`, and `--log-max-archives` to control rotation and retention. The local browser displays whether recording is enabled.

## HTTPS with Caddy

Start Infernik behind Caddy with its external origin set:

```shell
infernik --home SERVER_DIR server serve --public-origin https://models.example.com
```

Set `INFERNIK_DOMAIN=models.example.com` in the Caddy service environment and use [deploy/Caddyfile](deploy/Caddyfile). The gateway binds only to `127.0.0.1:8090` and rejects other host origins. Caddy preserves the external host and handles certificates and HTTPS redirects for eligible domains. Use [deploy/Caddyfile.internal](deploy/Caddyfile.internal) for a private hostname, and install the internal CA root into the relevant client trust stores. Do not disable certificate verification. The sample intentionally does not enable proxy access logging. Configure network access at the proxy and keep the backend port private.

For this alpha, prefer a trusted LAN or VPN and limit who can connect. HTTPS secures transport but does not replace inference permissions or private access to the server's state.

To reproduce the qualification from the source checkout, use `python tools/smoke_server.py --qwen QWEN_SNAPSHOT --vision SMOLVLM_SNAPSHOT --caddy PATH_TO_CADDY`. The smoke creates temporary accounts and model references without copying checkpoints. It uses an ephemeral internal CA and verifies TLS without modifying the system trust store.
