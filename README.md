# Infernik

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/infernik-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/infernik-light.svg">
  <img alt="Infernik logo" src="assets/infernik-light.svg" width="460">
</picture>

Infernik is an Ollama-style runner for compatible Transformers checkpoints from Hugging Face, ModelScope, or a local directory. It also supports registered or imported local GGUF files. Save a model configuration, run it offline, and connect existing apps through OpenAI-compatible APIs.

- **Infernik** is the single-user CLI and local API. It manages downloads, cached models, and running workers without an account system.
- **Infernik Server** uses the same model definitions and worker code behind a shared gateway with per-user API keys, model permissions, usage accounting, and terminal administration. It can run multiple model workers concurrently. CPU deployments have been tested on Windows, Linux, and macOS. See [server validation](SERVER.md#validated-deployments) for GPU coverage.

Infernik Server supports HTTPS through Caddy. The personal edition runs on loopback without requiring a reverse proxy. See [the server guide](SERVER.md) to set up accounts, deploy models, and connect clients.

Maintainers can run the **Real inference smoke** workflow from the GitHub Actions tab. It downloads a pinned public Qwen checkpoint and tests offline CPU inference through the authenticated gateway on Linux and macOS. It does not run on pushes or pull requests and is not a release gate.

## Validated configurations

Infernik requires Python 3.11 or newer. Real inference tests cover Python versions through **3.15** and PyTorch through **2.15**. These results describe specific combinations, not package version limits.

| Backend | Tested environment | Inference coverage |
| --- | --- | --- |
| CPU | Windows 11 x64, PyTorch 2.15.0 CPU, Transformers 5.26.0 | Text and vision, including native Molmo 3 4B and 8B NF4 exports |
| CPU | Ubuntu 24.04 x64 and macOS 15 ARM64, PyTorch 2.15.0, Transformers 5.26.0 | Authenticated Qwen text requests |
| NVIDIA CUDA 13.4 | Windows 11, RTX 4070, Python 3.15.3, PyTorch 2.15.0, Transformers 5.27.1, bitsandbytes 0.51.0 | Molmo 3 4B and 8B NF4 text and image chat |
| AMD ROCm 10.2 | Ryzen laptop targeting `gfx1152`, Python 3.14, Transformers 5.26.0 | User-verified Molmo 3 4B NF4 image inference |
| GGUF | Windows 11, RTX 4070, llama.cpp `1.1.1-dev` build 13219 | Gemma 4 12B, Qwen4 35B A3B and Cyber-Frost 35B text and image chat, plus D1 3B and Clef Flash System One decisions |

Separate user validation confirmed **ROCm 10.1**, **Transformers 5.27.0** and **llama.cpp 1.1.1**. The [desktop test record](PLAN.md#windows-rtx-4070-validation) covers one model at a time with the development changes. The [server guide](SERVER.md#validated-deployments) describes authenticated and concurrent tests. Multi-GPU placement, MPS and Metal remain unqualified.

## Model storage

Starting with `0.2.0`, open **Models** in personal browser chat, or start `infernik settings --open` without loading a model. The Models view lists installed checkpoints and can pull a pinned Transformers snapshot, register or import local Transformers and GGUF files, move managed copies, or remove a model. Enter paths on the Infernik host. The browser shows the phase and result of each operation.

Stop a model before moving or removing it. Review the source and destination before confirming a browser move. The CLI uses `infernik move NAME DIRECTORY` and `infernik remove NAME`. Removing a reference leaves the original files untouched. Use `infernik remove NAME --yes` to delete an Infernik-managed copy.

Starting with `0.2.1`, **Models → Transformers settings** lets you opt an individual model into optional Hugging Face Hub kernels. This is off by default, including for existing registrations. Use `infernik configure-transformers NAME --use-hub-kernels` to opt in or `--no-use-hub-kernels` to turn it off. Restart the model to apply changes. Enabling kernels can download and run optional code and may require extra dependencies. `USE_HUB_KERNELS=NO` still disables them globally. Leaving kernels off does not disable CUDA or bitsandbytes NF4.

After installing with `python -m pip install -e ".[hub]"`, use `infernik pull hf:OWNER/REPO --name example` or `infernik import DIRECTORY --name example` to install a compatible safetensors snapshot. Models default to `~/.infernik/models`. Use `INFERNIK_HOME` to relocate the registry and its default model root, or `infernik storage DIRECTORY` to change only the default model root. Use `--storage DIRECTORY` during installation for a per-model override, and `infernik move example DIRECTORY` to relocate an installed model. Use `infernik storage DIRECTORY --preview` before migrating default-managed models with `--move-existing`. Server operators manage storage by pointing these commands at the separate server directory.

### Sideload a checkpoint offline

Bring a complete, unpacked Transformers checkpoint folder from another machine, shared drive, or other approved source. It needs the model config, tokenizer files, any processor files, and all safetensors shards. With the inference runtime already installed, these commands run offline without a hub login.

```shell
infernik register "D:/models/example" --name example
infernik list
infernik serve example --open
```

`infernik list` shows model names, tasks, backends, placement, and full paths in aligned columns. Use `infernik list --json` in scripts.

`register` reads the folder in place. Keep the drive available and leave the files unchanged while serving. `infernik unregister example` removes the reference, not the files. Use `infernik import DIRECTORY --name example` instead for a managed copy that Infernik can move later. Add `--task vision` when adding a supported image model. You can also pull compatible public checkpoints from ModelScope with `infernik pull modelscope:OWNER/REPO --name example` when that hub is reachable.

### Run a local GGUF

Install with `python -m pip install "infernik[gguf]==0.2.2"`. Supply a compatible `llama-server` binary for your OS and hardware. Set its absolute path in **Settings → GGUF runtime**, set `INFERNIK_LLAMA_SERVER`, or put it on `PATH`. The GGUF backend does not require Transformers or PyTorch. To run both backends, install `infernik[hub,runtime,gguf]==0.2.2`.

For the unified llama.cpp 1.1.1 CLI, set `INFERNIK_LLAMA_SERVER` or the GGUF runtime setting to the absolute path of `llama` or `llama.exe`. Infernik adds `serve` automatically. On Windows it appends PyTorch's library directory, when available, to the child process PATH for CUDA DLL discovery.

```powershell
$env:INFERNIK_LLAMA_SERVER = 'C:/llama.cpp/llama-server.exe'
infernik register 'D:/gguf/text/model.gguf' --name text
infernik serve text --device cpu --open
```

Pass the first standard shard for a split GGUF. Infernik 0.2.2 also accepts a metadata-only first shard when the remaining shards contain the weights. For vision, pass the matching `--mmproj PATH` next to the main model. Infernik validates the bundle, and `import` copies only those files into managed storage. Running a local GGUF does not contact a model hub. Leave the files in place while running an in-place registration.

Use `--device auto` to let llama.cpp choose placement. This setting worked for both 35B Q4_K_M models on the 12 GB RTX 4070 with 64 GB system RAM. Use `--device cuda` for explicit GPU placement when the model fits. Configure the context in Settings (default 4096 tokens). GGUF vision and tool calling depend on the specific model, projector, template, and llama.cpp build. Use the same Chat Completions or Responses clients as for Transformers models. This release does not bundle llama.cpp, download GGUFs from hubs, or fall back to loading GGUFs through Transformers.

Use **Models → GGUF settings** to override context, GPU layers, threads, Flash Attention, and speculative mode for an individual model. The equivalent CLI is `infernik configure-gguf NAME --context 8192 --gpu-layers 20`. Stop and restart the worker to apply changes. In CLI deployment, explicitly configured worker threads take precedence over model defaults.

Keep an external DSpark GGUF next to the target and select it on the Models form, or use `infernik register TARGET.gguf --name example --draft DRAFT.gguf --speculative dspark --draft-max 7`. Use `--speculative mtp` for a compatible embedded MTP head, without passing a draft path. The runtime checks the selected llama-server build and requires startup confirmation of speculative decoding. Infernik moves and removes the draft with the rest of a managed bundle.

### Bring a local Ollama Modelfile

Use **Models → Import an Ollama Modelfile** to preview the file and then register or import it. Relative `FROM` paths resolve from the Modelfile's directory. Local checkpoint directories and multi-file GGUF exports with split weights, an identified projector, or a recognized DSpark draft are supported. Ollama registry tags are not resolved.

```shell
infernik modelfile PATH_TO_MODELFILE --name example
infernik modelfile PATH_TO_MODELFILE --name example --register --accept-unsupported
```

Use `--import` instead to copy into managed storage. GGUF imports map `num_ctx`, `num_gpu`, `num_thread`, and sampling defaults `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `seed`, and repeatable `stop`. Infernik lists other directives as not applied and requires acknowledgment before proceeding. It uses the checkpoint's native chat template instead of executing Ollama Go templates.

## Local chat

Choose a Python version with wheels for your runtime. CPU tests used Python 3.11 and the RTX 4070 tests used Python 3.15. If you plan to use an NVIDIA or AMD GPU, follow the GPU installation steps below before installing Infernik.

```shell
python -m pip install "infernik[hub,runtime]==0.2.2"
```

If your system drive is low on space, put the virtual environment, pip cache and temporary directory, `INFERNIK_HOME`, and `HF_HOME` on a larger drive before installing and downloading models. A hub pull needs temporary room for the download and the managed copy.

```shell
infernik pull hf:HuggingFaceTB/SmolVLM-256M-Instruct --name vision --task vision
infernik serve vision --device cpu --open
```

Open `http://127.0.0.1:8080/` if your browser doesn't open automatically. Send a message or attach PNG, JPEG, or WebP images. The model is loaded from its local snapshot, so chat does not need Internet access after installation. This test build serves one model per process and keeps browser history only until you reload or start a new chat. Press Ctrl+C in the terminal to stop the runner. For a one-shot text prompt, use `infernik run vision "Say hello"`.

OpenAI-compatible clients can point to `http://127.0.0.1:8080/v1` and use the model's local alias. Infernik supports model listing, streaming and non-streaming Chat Completions (`/v1/chat/completions`), and stateless Responses (`/v1/responses`). Both generation endpoints accept text and, for a vision model, inline image data URLs. Send the message history again on each Responses request. Stored response chains, hosted tools, remote images, structured text outputs, and embeddings are not supported.

### Install with PyTorch CUDA or ROCm

These steps apply to the Transformers backend. GGUF acceleration is configured separately through `llama-server`.

Install a matching pair of PyTorch and TorchVision GPU wheels **before** installing Infernik. The older pinned examples below are for Python 3.11–3.14 on x86-64. For Python 3.15 or CUDA 13.4, select compatible wheels for that environment. [PyTorch install selector](https://pytorch.org/get-started/locally/) · [Versioned wheel commands](https://pytorch.org/get-started/previous-versions/)

**NVIDIA CUDA 13.4 on Windows**

The Python 3.15 desktop used `torch==2.15.0+cu134` and `torchvision==0.29.2+cu134`. If this pair is already installed, skip the older wheel commands and proceed to the runtime check below.

**Earlier CUDA examples for Windows or Linux** (choose one)

```shell
# CUDA 12.6
python -m pip install "torch==2.12.1+cu126" "torchvision==0.27.1+cu126" --index-url https://download.pytorch.org/whl/cu126

# CUDA 13.0
python -m pip install "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" --index-url https://download.pytorch.org/whl/cu130
```

**Earlier AMD ROCm example for Linux** (ROCm 7.2)

```shell
python -m pip install "torch==2.12.1+rocm7.2" "torchvision==0.27.1+rocm7.2" --index-url https://download.pytorch.org/whl/rocm7.2
```

For **AMD ROCm on Windows**, use AMD's Windows-specific wheels and the Python version listed for your GPU. The Linux ROCm command does not install Windows wheels. [AMD Windows installation guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html) · [AMD Windows support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html)

Install Infernik in the same environment. For NF4 checkpoints, also install a compatible `bitsandbytes` build. Check the actual runtime versions before starting a registered model.

```shell
python -m pip install "infernik[hub,runtime]==0.2.2"
python -c "import sys, torch, transformers; print('Python', sys.version.split()[0], 'Transformers', transformers.__version__, 'PyTorch', torch.__version__, 'CUDA', torch.version.cuda, 'ROCm/HIP', torch.version.hip); assert torch.cuda.is_available(), 'PyTorch cannot access a GPU'; print(torch.cuda.get_device_name(0))"
infernik serve vision --device cuda --open
```

Use `--device cuda` for both NVIDIA CUDA and AMD ROCm because PyTorch exposes both through `torch.cuda`. Replace `vision` with your registered model alias. Explicit device selection makes Infernik fail rather than silently use the CPU when PyTorch cannot see the GPU. A successful PyTorch check confirms GPU access, not checkpoint compatibility. [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html)

A user verified Molmo 3 4B NF4 image inference on an AMD Ryzen laptop targeting `gfx1152` with Infernik 0.2.1, ROCm 10.2, Python 3.14, Transformers 5.26.0, and bitsandbytes. Experimental AOTriton Flash Attention was enabled, and the run used about 7.9 GB of shared GPU memory. This result applies to that configuration and is separate from the ROCm 7.2 installation example above.

### Agentnik and function calling

Start a tool-capable text model such as Qwen2.5-Instruct and add an Agentnik connection with base URL `http://127.0.0.1:8080/v1`, the installed model alias, and either the Chat Completions or Responses protocol. Infernik proposes function calls. Agentnik executes the permitted tools and sends the results back. The model listing exposes `capabilities.tool_calling`.

Tool calling currently requires a Qwen text model with a compatible tool chat template. For a strict function schema, Infernik validates completed arguments before emitting the call. It does not constrain token generation, so invalid calls are rejected rather than repaired. Run `python tools/smoke_agentnik.py --agentnik PATH_TO_AGENTNIK --checkpoint PATH_TO_QWEN_SNAPSHOT` to test both protocols with Agentnik’s local calculator and an existing checkpoint.

For a text-only smoke test with ModelScope:

```shell
infernik pull modelscope:Qwen/Qwen2.5-0.5B-Instruct --name qwen
infernik run qwen "What is two plus two?" --device cpu
```

## System One decisions

Use `POST /v1/systemone` for decision-capable GGUF models and Transformers checkpoints with an explicit decision profile. Check `capabilities.system_one` in `/v1/models`. GGUF vision models need a compatible llama.cpp server and a matching `--mmproj`. D1 3B and Clef Flash both passed text and image `choice` requests on the personal API. Transformers scores the logits for the declared labels directly without generating chat text.

```shell
infernik register CHECKPOINT_DIR --name jev --task vision --decision-profile jev-vision
infernik serve jev
```

The built-in `jev-vision` profile is for the original Jev-Vision-0.8B safetensors checkpoint. To configure an existing alias without copying weights, run `infernik decision-profile jev jev-vision` and restart the worker. The final argument can also be a custom profile path or `none` to disable System One for that Transformers alias. `register`, `import`, and `pull` all accept `--decision-profile`.

```json
{
  "model": "jev",
  "state": "The lamp is red.",
  "questions": {
    "color": {
      "type": "choice",
      "instructions": "What color is the lamp?",
      "criteria": {"red": null, "blue": null}
    }
  }
}
```

The route accepts `choice`, `noul`, and `score`. Vision requests accept inline PNG, JPEG, or WebP, including the raw base64 `images` format sent by Agentnik and Promptnik. It does not stream or fetch image URLs. Infernik Server applies the same API key, model grants, and usage accounting as chat.

For another checkpoint, create a TOML profile matching the prompt and output labels it was trained on. This example shows numeric labels, a reversed binary label order, and different displayed and scored labels.

```toml
name = "numeric-decision"
prompt = """
Context: $state
Question: $question
${options}Answer:
"""
option_template = "$label. $key$description_suffix\n"
noul_order = ["false", "true"]

[labels]
choice = [{text = "[1]", token = "1"}, {text = "[2]", token = "2"}]
noul = ["N", "Y"]
score = ["0", "1", "2"]

[temperatures]
choice = 0.8
```

Include only the question types the model supports. Labels map to criteria in request order for choice and score, and in `noul_order` for binary questions. Each scored label must resolve to one distinct, non-special tokenizer token, including any leading space the model expects. For vision, add `$images` where the image markers go and set `image_marker` to the checkpoint's image placeholder. Infernik stores a copy of the profile in its registry. Custom decision heads and multi-token answers are not supported.

## Performance logs

`infernik logs` prints the path to the versioned JSON Lines file. It records model load time, time to first generated token, request duration, prompt and completion tokens, estimated decode rate, and process RAM/CPU samples. Available device metrics include PyTorch CUDA allocation and MPS allocation. Records carry session, request, and model identifiers, but no prompts, images, or generated text. The file remains local and is not rotated automatically in this build.

## Conversation logs

Personal conversation logging is off by default. Enable it in Settings or for an invocation of `run` or `serve`:

```shell
infernik serve vision --log-conversations --log-retention-days 14 --log-max-mib 64 --log-max-archives 10
```

`infernik logs --conversations` prints the log path. The JSONL log records the full input message history, including image data, and the full generated reply or any partial text emitted before a cancellation or error. Use the request ID to join entries with performance records. The log stores sensitive content unencrypted on disk, so keep the Infernik data directory private.

By default, the conversation log rotates on a new UTC day or before exceeding 64 MiB, and retains up to 10 archives for up to 30 days. Retention runs at startup and on writes, not while Infernik is stopped. Limits apply to files, and a single large record is kept intact. The multi-user server enables conversation logging by default, with access and retention managed by server operators.

## Configuration

Open **Settings** in browser chat or run `infernik settings --open` to configure Infernik without loading a model. The form manages the default model, storage root, device, local port, browser launch, default output limit, and conversation log policy. Save and restart the runner to apply its settings. Changing the default storage root does not move existing models. The location of Infernik’s own data directory is selected before startup with `INFERNIK_HOME` or `--home`.

- **`infernik.toml`** stores settings in the Infernik data directory. You can hand-edit it while Infernik is stopped. Saving through the form regenerates the file, including its comments. Explicit CLI flags override defaults for the current invocation.
- **`models.toml`** records model aliases, revisions, paths, and integrity manifests for managed models. Infernik updates it when models are added or moved. Do not hand-edit it. On first use after upgrading from `0.1.0a1`, Infernik migrates the SQLite registry without moving weights and preserves `registry.pre-toml.sqlite3` as a backup.

## Development

With Python 3.11 or newer, install the checkout in editable mode and run the offline tests.

```shell
python -m pip install -e .
python -m unittest discover -s tests -v
```

To test inference from a checkout, install with `python -m pip install -U -e ".[hub,runtime]"`. Infernik tracks stable Transformers 5.x starting at 5.26.0.

See [PLAN.md](PLAN.md) for the shared architecture, parallel milestones, and release gates. See [AGENTS.md](AGENTS.md) for contributor guidance.
