# Infernik development plan

## Product boundary

One Python project, two entry points to the same model runner. The personal edition is a local developer utility. Infernik Server is a shared inference service, starting on one host. Hugging Face and ModelScope are model sources, not execution backends. A local directory is a third source. The shared workers run Transformers checkpoints and local GGUF models through their respective backends.

Both editions target Windows 11, Linux, and macOS. CPU inference has passed on all three. Record accelerator results by hardware, runtime, checkpoint and interface. See the [compatibility table](README.md#validated-configurations) for a summary.

## Windows RTX 4070 validation

The personal API served seven local registrations one at a time on Windows 11 x64 (build 26300), Intel Core i7-14700K, 64 GB RAM, NVIDIA RTX 4070 12 GB and driver 610.88. The installation used Python 3.15.3 and Infernik 0.2.1 with the development changes through `6ef57d9`. Each server advertised its alias at `GET /v1/models` and stopped after testing.

| Checkpoint | Runtime and placement | Requests that passed |
| --- | --- | --- |
| Native Molmo 3 4B and 8B NF4 | PyTorch `2.15.0+cu134` (CUDA 13.4), Transformers 5.27.1, bitsandbytes 0.51.0 | Text and single-image Chat Completions on CUDA |
| Gemma 4 12B, Qwen4 35B A3B Q4_K_M, Cyber-Frost 35B Q4_K_M | llama.cpp `1.1.1-dev` build 13219 (`e3473aa5c`), `auto` | Text and single-image Chat Completions |
| D1 3B, Clef Flash | Same llama.cpp build, `auto` | Text and image `choice` requests through `/v1/systemone` |

The Molmo exports record source revisions `59552be9728184f8ed4a852100119619032ee864` (4B) and `c142d44cd6a01715a847701b4e6c6c40a5476590` (8B). The local GGUF registrations had no recorded upstream revisions. Each used its matching projector and a 4,096-token context. Qwen4 loaded all three shards, including its metadata-only first shard. Automatic placement allowed CPU offload.

All five chat models answered 2 + 2 correctly and identified a red PNG. Both decision models selected red from red and blue for a text description and the PNG. These 14 short requests cover personal serving. Long-context behavior, concurrent GPU workers and sustained throughput require separate tests.

The user also confirmed ROCm 10.1, Transformers 5.27.0 and final llama.cpp 1.1.1 in separate validation. Hardware and checkpoint revisions for those runs were not recorded. The [Molmo 3 results](#molmo-3-compatibility) include a distinct ROCm 10.2 configuration.

## Shared core

1. Define a versioned model specification with a local alias, source and repository or path, requested and resolved revision, runtime, and explicit load and generation settings. Store no credentials in the specification. The same specification should deploy on another host with compatible hardware.
2. Implement source adapters that resolve and fetch snapshots, report progress, and hand off to the shared storage layer. Reuse provider caches as download sources where practical, but managed installations must not depend on files outside their recorded location. Distinguish missing local files, denied access, and unsupported checkpoints. Offline mode must never download.
3. Put inference behind a worker interface covering start, readiness, stream, cancellation, usage, and stop. First evaluate supervising `transformers serve` against local snapshots. Validate lifecycle, cancellation, and usage before committing to it. Use fake workers in routine tests.
4. Start with vetted text chat checkpoints using safetensors and built-in architectures. Record exact tested model revisions, runtime versions, and hardware. Treat CPU and a Windows CUDA smoke test as early targets, not compatibility promises.

## Model storage and moves

- Persist user configuration in `infernik.toml` and managed installation records in `models.toml`. Expose all persisted settings through the local web form, including before any model is installed. The server edition will restrict the configuration interface to administrators.
- Treat offline sideloading as a first-class source. The CLI supports both managed `import` and in-place `register` from an unpacked checkpoint. Keep referenced paths outside managed relocation or deletion, reject incomplete indexed snapshots, and report missing drives at startup. Server-side registration and import are operator-terminal operations against the separate server directory.

- Keep a local installation record that maps a model and resolved revision to its managed directory. Keep host-specific storage paths out of the portable model specification. Default to `~/.infernik/models` when unset, using the service account profile in server mode.
- Allow a configurable default for new installs and an override per model, including another volume at install time. Changing the default never silently moves existing installs. Let users request a move for an installed model or migrate all managed installs under the old default, with a preview of destinations and per-model results. Leave per-model overrides alone during a default-root migration.
- Have Infernik perform the move without a re-download. Block new loads during relocation and require any active worker to stop first. Check space and conflicts, copy into a staging directory on the target volume, verify the files against their manifest, and switch the installation record only after the destination is ready. Keep the original usable until the switch succeeds. If cleanup fails afterward, report the leftover copy without undoing the successful switch. Never move or delete unmanaged local imports or provider caches.
- In server mode, only administrators can set the default or per-model locations and initiate moves. Check authorization before inspecting or changing server paths, and record storage changes in the admin audit history.
- Test multiple roots, a simulated cross-volume move, collisions, an interrupted copy, restart after switching locations, and denied server requests on all three targets. Separately verify a real move between drives on Windows 11 and between mounted volumes on Linux and macOS.

## Personal model management

The GGUF worker supports explicit unified `llama serve` commands alongside standalone `llama-server`. Verify model inference separately from device discovery.

Split GGUF validation accepts a metadata-only first shard and checks declared tensor totals across the bundle. Runtime support for each architecture still depends on the selected llama-server build.

1. Implemented a personal Models view with shared model operations for listing, local registration, managed import, pinned Transformers hub pull, verified moves, and removal. Browser jobs report their phase and result, and moves show their source and destination before confirmation. Removing an in-place registration leaves source files untouched. Stop a loaded model before moving or removing it.
2. Implemented typed per-model llama-server overrides, including context, GPU layers, threads, Flash Attention and speculative settings. Managed bundles track split GGUF, projector and DSpark draft files. Embedded MTP and DSpark are selected separately and require backend startup confirmation. Both interfaces expose the settings and draft selection.
   - Qwythos-v2 9B MTP with its projector activated embedded MTP and returned the expected text answer on Windows CPU using llama-server `b11723-31288c9c6`. DSpark argument and storage tests use fixtures. Real DSpark inference remains unqualified.
3. Implemented local Ollama Modelfile preview and import or registration in both interfaces. Relative paths resolve beside the Modelfile. Supported GGUF parameters map explicitly and unsupported directives require acknowledgment. Tests cover single-file GGUF, multi-file D1 and Clef-style exports, native draft metadata, and local safetensors directories.
   - Verified the real D1:3B and Clef Flash Modelfiles on Windows using in-place registration. Each resolved the correct projector and 16,384-token context and flagged the Ollama template as not applied. A separate Chrome smoke using fixture weights covered preview, managed import, editing context, move, and removal while preserving the original.
4. Hub kernels default to off for Transformers deployments, including existing model records. Operators can opt a model in through the personal Models view or CLI. The shared worker passes the explicit setting at load time and Transformers retains its global environment disable.

## Parallel first milestones

The first alpha prioritizes the shared core and personal edition. It runs one foreground model per process, with CLI shutdown via Ctrl+C, local browser chat with image attachments, a loopback chat API, and versioned JSONL performance and resource events. Background worker management (`ps` and `stop`) and the shared Server gateway follow the alpha.

| Track | First usable slice | Acceptance test |
|---|---|---|
| Personal | `pull`, `list`, `run`, `ps`, `stop`, model placement and relocation, and a loopback OpenAI-compatible chat endpoint | Pull from each hub, move one installed model to another volume without moving the other, and run the relocated model offline from an existing client. Stopping a worker releases its resources. |
| Server | Private workers behind an authenticated gateway, admin-managed users and service keys, model allowlists, admin-only storage operations, and a usage report | Deploy a model specification made locally. An admin can move it and a regular user cannot. One user can stream and another is denied before dispatch. A completed request is attributable to the right user, model revision, and request ID. |

Begin both tracks with a fake backend against the shared contracts. Integrate the first real runtime once the contracts work on both sides. Use the same generation session for OpenAI-compatible Chat Completions and stateless Responses. Both endpoints support text and inline images, with separate streaming schemas. The server must apply the same authentication, permissions, limits, and request accounting to both routes. Validate stream cancellation and usage on disconnects. Missing token counts should be recorded as unknown, not zero. Performance logs contain metadata and token counts only. The separate conversation log records complete input messages, image bytes, and generated replies. It is opt-in for personal runs and enabled by default on the planned multi-user server. Server administrators control access, retention, and rotation. Derive the logged principal from gateway authentication, restrict transcript access separately from analytics, and make the logging behavior visible to users.

### Agentnik tool calling

- The development runner supports function calling with Qwen text checkpoints that provide a compatible tool chat template. It advertises model capability and rejects tool requests on unsupported models instead of silently dropping them.
- Keep one internal representation for tool definitions, calls and results. For Chat Completions, emit structured `tool_calls`, preserve IDs, and accept `role: tool` results keyed by `tool_call_id`. For Responses, emit `function_call` items and typed streaming events, then accept `function_call_output` keyed by `call_id`. Keep the item ID, call ID, name, and arguments consistent through stream completion.
- Infernik generates tool requests but does not execute them. Agentnik owns execution and permissions. Infernik validates tool names, argument JSON, strict schemas when requested, and result matching. Hosted tools and provider-managed state remain out of scope.
- Both streaming protocols passed a real local round trip on Windows 11 x64 CPU using Python Agentnik checkout `50dfaf3` and Qwen2.5-0.5B-Instruct at `186d8559ad54c32cf47dc3a8225f993742c507b8`. Agentnik's calculator executed the call and the model incorporated the returned value. Run `tools/smoke_agentnik.py` to repeat it. This qualifies the Python client adapters, not every Agentnik UI workflow or checkpoint.

### Alpha qualification

- Windows 11 x64, Python 3.11.6, PyTorch 2.15.0 CPU, Transformers 4.57.6.
- Hugging Face SmolVLM-256M-Instruct at `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` streamed a correct color description for an uploaded image in Chrome.
- ModelScope Qwen2.5-0.5B-Instruct at `186d8559ad54c32cf47dc3a8225f993742c507b8` ran after a managed move between directories on D:, with outbound socket connections blocked during inference. A physical cross-volume move was not exercised.
- This initial run covered Windows CPU. The [release plan](#release-plan) records subsequent Linux and macOS CPU runs. Routine CI uses offline fixtures.

### Server HTTPS with Caddy

- Make Caddy the supported public-facing reverse proxy for Infernik Server. Ship a sample Caddyfile. On a single host, bind the authenticated gateway to loopback behind Caddy and keep inference workers private. Caddy terminates TLS, while Infernik remains responsible for authentication and authorization. The personal edition stays loopback-only and does not require Caddy.
- Document automatic certificate issuance and renewal for eligible public DNS names and Caddy's internal CA for private deployments. For the internal CA, document how administrators distribute trust to browser and API clients without disabling certificate verification. [Caddy automatic HTTPS](https://caddyserver.com/docs/automatic-https)
- Configure the gateway's expected external HTTPS origin and trust forwarded headers only from the designated proxy. Verify HTTPS access for browser chat and API clients, HTTP-to-HTTPS redirects, secure session cookies, and streaming and cancellation through the proxy. Keep credentials and conversation content out of proxy access logs. [Caddy reverse proxy](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy)

### Server device placement

- Support multiple resident models and overlapping requests on one host. Administrators can assign each deployment to CPU, to one GPU, or to a selected group of GPUs. CPU and GPU deployments can run at the same time. The personal runner keeps its simpler single-model foreground workflow.
- Distinguish separate models on separate GPUs from one model split across selected GPUs. For the latter, the runtime must explicitly support sharding the model on that device group. Replicas are a separate throughput option, not a substitute for sharding. Reject an unsupported placement and explain why instead of silently using another device or falling back to CPU.
- Store hardware assignments and resource limits in server deployment settings, not in portable model definitions or the installed-model catalog. Give each deployment an isolated worker and route requests by model alias. Allow administrators to set CPU thread and RAM budgets, GPU memory reservations, and per-deployment concurrency limits. Report assigned devices, worker state, queue depth, and measured resource usage. A failed load must not take down unrelated deployments.
- Qualify three cases independently: two CPU models answering concurrently; two models on different GPUs answering concurrently; and one model executing across an explicitly selected set of GPUs. Confirm actual device use and verify that an unavailable or incompatible assignment is rejected. Hosted package CI is not evidence of multi-GPU inference.

Next, add per-principal concurrency and usage limits, key rotation and revocation, admin audit history, and usage export. Defer billing, multi-node scheduling, and additional modalities until the single-host flows are reliable. Evaluate alternative runtimes if needed to meet the single-host placement and throughput requirements.

### First server alpha qualification

- `0.1.0a3` implements bearer-key principals, key rotation/revocation, per-model grants, private model workers, per-principal concurrency limits, usage totals, read-only admin API, terminal administration, and browser sign-in. Conversation capture defaults on for server deployments.
- Windows 11 x64, Transformers 5.26.0, PyTorch 2.15.0 CPU, and Caddy 2.11.9. Two isolated CPU workers ran Qwen2.5-0.5B text and SmolVLM-256M vision concurrently behind Caddy HTTPS with its internal CA. The smoke covered distinct user grants, denial before inference, text and image responses, progressive Responses streaming, Chrome sign-in/sign-out, request accounting, transcript attribution, and key revocation.
- Later tests covered Linux and macOS CPU inference and one authenticated GGUF decision model on the RTX 3050. Concurrent GPU placement, MPS, multi-GPU sharding and public ACME issuance remain unqualified. Hard memory budgets, automatic worker restart, token quotas, and browser-based server administration are follow-up work.

## GGUF compatibility

- The shared catalog supports in-place registration and managed import of a local GGUF, its standard split shards, and an explicit matching vision projector. Deployment uses a private, authenticated llama.cpp child without downloading model files or exposing llama.cpp's UI. Both the personal and shared gateways keep their existing inference APIs and accounting.
- Windows 11 x64 qualification used llama.cpp build `b11723-31288c9c6`. FrogNano 4B on CPU completed real Agentnik calculator round trips through both streaming protocols. Jev Vision 0.8B Q4_K_M with its BF16 projector returned the expected image description through Responses, and NVIDIA reported the native worker PID on the RTX 3050. A Caddy HTTPS smoke served a Transformers text worker alongside a GGUF vision worker on CPU and verified authorization, tokens, and transcript attribution.
- Standard split-file movement is covered by fixtures. GPU groups, macOS Metal, Linux hardware, and other architectures remain unqualified. GGUF hub downloads, automatic projector selection and packaged llama.cpp binaries are follow-up work. DSpark sidecars have fixture coverage.

## System One decision models

- Alpha `0.1.0a5` introduces native `/v1/systemone` for decision-capable llama.cpp workers and explicitly profiled Transformers checkpoints. Authorize before dispatch, keep input and output token counts, and record request bodies and answers only in the configured content log. Do not emulate decisions through chat generation.
- Qualified Jev Vision 0.8B Q4_K_M and its BF16 projector with llama.cpp build `b11723-31288c9c6` on the Windows RTX 3050. Both personal and authenticated server routes selected the correct red/blue option from different images, including Agentnik's base64 image format. [Native llama.cpp contract](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-v1systemone-typesafe-compatible-system-one-api)
- Native Transformers support uses an explicit profile and normalizes final-position logits only across the declared option tokens. The built-in Jev-Vision profile targets the original 0.8B safetensors weights. Custom TOML profiles can assign their own prompt, labels, binary order, and temperatures. Support is not inferred from architecture alone. [Jev-Vision model card](https://huggingface.co/IntelligenceLab/Jev-Vision-0.8B)
- The original Jev-Vision BF16 checkpoint passed image-based choice, noul, and ordered score checks on Windows CPU with Transformers 5.26.0 and PyTorch 2.15.0 through the authenticated gateway. Wider checkpoint, device, and calibration testing remains open.

## Molmo 3 compatibility

The original 4B weights and native 4B and 8B NF4 exports passed single-image chat on the configurations below. See [RTX 4070 validation](#windows-rtx-4070-validation) for the Python 3.15 run. Video, structured grounding and multi-user Molmo deployment remain unqualified.

- The development runtime requires [Transformers 5.26.0](https://github.com/huggingface/transformers/releases/tag/v5.26.0) or newer within the 5.x series. Test new stable releases against the Qwen and SmolVLM reference checkpoints as the runtime advances. The local Molmo3-4B config and processor resolve to the native classes with `trust_remote_code=False`. Loading weights and generating a reply are separate qualification steps.
- Transformers 5.26.0 passed the existing Qwen text and SmolVLM single-image streaming smoke cases on Windows 11 x64 with Python 3.11.6 and PyTorch 2.15.0 CPU. These results do not qualify the Molmo 3 weights or accelerator paths.
- Qualified the original Ai2 Molmo3-4B safetensors snapshot (local Hub revision metadata `59552be9728184f8ed4a852100119619032ee864`) for offline single-image chat on Windows 11 x64, using native Transformers 5.26.0 and PyTorch 2.15.0 CPU (float32, eight threads). In-place registration on D: required no weight copies. Personal Chat Completions returned “Red” for a red PNG and Responses returned “Blue” for a blue PNG. Load took 33.3 seconds, first token took 15.0 seconds on both requests, and the highest sampled process RSS was 18.9 GiB. The model shut down cleanly.

- The reviewed Molmo3-4B decoder NF4 snapshot did not load through Infernik on Windows 11 x64 CPU with Transformers 5.26.0, PyTorch 2.15.0, and bitsandbytes 0.50.2. Native weight conversion tried to split the packed fused QKV tensor using unquantized projection sizes, so inference never started. The snapshot's preparation report records a separate reload on NVIDIA L4 with Transformers 5.5.3. That result does not qualify the Infernik runtime. Retest with an NF4 artifact prepared for the current native layout or after upstream conversion handles the packed checkpoint.
- A fresh export from the original 4B weights passed with that same Infernik runtime on the i7-11800H (eight CPU threads). Quantize after native conversion, keep non-decoder layers and NF4 compute in BF16, and save with `save_original_format=False` so packed weights retain their native layout. The separate artifact has 4.53 GB of safetensors and reloaded with all 252 targeted decoder projections still in NF4. Offline personal Chat Completions returned “Red” and Responses returned “Blue” for the matching PNGs. Load took 6.4 seconds, first token took 39.2–39.4 seconds, and the highest sampled process RSS was 4.9 GiB. The worker shut down cleanly. This qualifies the new local export, not the older NF4 artifact or any GPU or multi-user configuration.

- A fresh native Molmo3-8B NF4 export from source revision `c142d44cd6a01715a847701b4e6c6c40a5476590` passed the same Windows CPU checks with Transformers 5.26.0 and bitsandbytes 0.50.2. It reloaded all 252 targeted projections in NF4, correctly returned red and blue on the personal API, and shut down cleanly. The 7.41 GB safetensors file loaded in 9.3 seconds, first token took 67.8 seconds for each image, and the highest sampled process RSS was 7.7 GiB.

- Windows 11 x64 CUDA 13 smoke test on the RTX 3050 Laptop GPU passed for Qwen2.5-0.5B and the native Molmo3-4B NF4 export with Infernik 0.1.0, Python 3.11.6, PyTorch 2.14.1+cu130, and Transformers 5.26.0. Molmo used bitsandbytes 0.50.2 and `USE_HUB_KERNELS=NO` to avoid an uncached optional Hub kernel in offline mode. It returned “Red” from a red PNG with all 252 NF4 projections on the CUDA device and shut down cleanly. Peak PyTorch CUDA allocation was 4.40 GiB, above the GPU's 4 GiB of physical VRAM, so this is not a dedicated-VRAM fit claim. The native Molmo3-8B NF4 export also passed offline in the same CUDA environment with all 252 NF4 projections on CUDA, correct red and blue replies, and clean shutdown. It loaded in 12.4 seconds, reached the first token in 30.5–33.6 seconds, and peaked at 7.16 GiB of PyTorch CUDA allocation. This exceeds dedicated VRAM and does not measure the exact shared-memory split. An earlier Python 3.15 environment on this laptop hit native access violations during Qwen load or generation. The later RTX 4070 test used different hardware and Molmo checkpoints.

- The user verified image inference on an AMD Ryzen laptop targeting `gfx1152` with Infernik 0.2.1, ROCm 10.2, Python 3.14, Transformers 5.26.0, and bitsandbytes (version not reported). The native Molmo 3 4B NF4 export for Transformers 5.26.0 ran image inference successfully with experimental AOTriton Flash Attention enabled. Reported shared GPU memory usage was about 7.9 GB. This result does not qualify the 8B export or other ROCm configurations.

## Release plan

- Release `0.2.2` supports the unified `llama serve` command and split GGUF models with metadata-only first shards. The personal CLI aligns `infernik list` columns and keeps the JSON format unchanged.
- Release `0.2.1` adds per-model opt-in for Transformers Hub kernels.

- [Real inference smoke](.github/workflows/inference-smoke.yml) is a separate, manually dispatched workflow. It passed on Ubuntu 24.04 x64 and macOS 15 ARM64 with Qwen2.5-0.5B-Instruct at `7ae557604adf67be50417f59c2c2f167def9a775`, PyTorch 2.15.0 and Transformers 5.26.0. Both runners tested installed-package offline CPU inference, authorization, a known-answer response, output token reporting, and clean worker shutdown. Standard push and release checks do not invoke it. This run does not qualify accelerators, vision, or cross-volume moves.
- Release `0.1.0` includes the previously released local and multi-user runtimes, including GGUF and System One, as well as the opt-in workflow. The release number does not expand the hardware and checkpoint compatibility claims above.
- Release `0.2.0` adds personal browser model management, per-model GGUF settings and speculative draft configuration, and local Ollama Modelfile preview and import.

- GitHub repository: `nikspence/infernik`. PyPI project: `infernik`. Start with one distribution and keep server dependencies optional if practical.
- Infernik is licensed under [Apache 2.0](LICENSE). [Package checks](.github/workflows/ci.yml) build a wheel and source distribution on Ubuntu and test the installed wheel on Ubuntu, Windows Server x64, Windows 11 ARM64, and macOS ARM64. Routine tests do not load real checkpoints. Hosted CI does not qualify Windows 11 x64, GPU acceleration, or real cross-volume moves. Before claiming deployment support on a target, smoke-test a clean install, an offline inference run, worker shutdown, and an authenticated server request on that OS.
- PyPI Trusted Publisher setup is user-confirmed for `nikspence/infernik` and `release.yml`. [Publish release](.github/workflows/release.yml) runs on manual dispatch only. Once ready, push a `v<version>` tag matching `pyproject.toml`, then run `gh workflow run release.yml --ref v<version>`. The workflow expects the `pypi` environment to match the Trusted Publisher settings. It uses the same package checks before publishing the tested artifacts to PyPI and creating the GitHub release.
- Publish a tagged prerelease only after at least one documented real inference path works. Verify the GitHub release and install the exact published version from PyPI.
