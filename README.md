# Infernik

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/infernik-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/infernik-light.svg">
  <img alt="Infernik logo" src="assets/infernik-light.svg" width="460">
</picture>

Infernik is a planned Ollama-style runner for compatible Transformers checkpoints from Hugging Face, ModelScope, or a local directory. Save a known-good model configuration, run it offline once downloaded, and connect an existing app through an OpenAI-compatible API.

- **Infernik** is the single-user CLI and local API. It manages downloads, cached models, and running workers without an account system.
- **Infernik Server** uses the same model definitions and worker code behind a shared gateway with permissions, usage accounting, and administration.

## Model storage

After installing with `python -m pip install -e ".[hub]"`, use `infernik pull hf:OWNER/REPO --name example` or `infernik import DIRECTORY --name example` to install a compatible safetensors snapshot. Models default to `~/.infernik/models`. Use `INFERNIK_HOME` to relocate the registry and its default model root, or `infernik storage DIRECTORY` to change only the default model root. Use `--storage DIRECTORY` during installation for a per-model override, and `infernik move example DIRECTORY` to relocate an installed model. Use `infernik storage DIRECTORY --preview` before migrating default-managed models with `--move-existing`. Server storage administration is planned.

## Status

Both Infernik and Infernik Server target Windows 11, Linux, and macOS. These are deployment targets, not tested platforms yet.

The development CLI can install, relocate, and run models locally. Infernik Server is not implemented yet. Nothing has been published to PyPI.

## Local chat

Install the optional runtime with `python -m pip install -e ".[hub,runtime]"` on a Python version supported by PyTorch (Python 3.11 was used for the first smoke tests).

```shell
infernik pull hf:HuggingFaceTB/SmolVLM-256M-Instruct --name vision --task vision
infernik serve vision --device cpu --open
```

Open `http://127.0.0.1:8080/` if your browser doesn't open automatically. Send a message or attach PNG, JPEG, or WebP images. The model is loaded from its local snapshot, so chat does not need Internet access after installation. This test build serves one model per process and keeps browser history only until you reload or start a new chat. Press Ctrl+C in the terminal to stop the runner. For a one-shot text prompt, use `infernik run vision "Say hello"`.

OpenAI-compatible clients can point to `http://127.0.0.1:8080/v1` and use the model's local alias. Model listing and streaming or non-streaming chat completions are implemented. Use a loopback client only. Tools, embeddings, and the rest of the OpenAI API are outside this test build.

## Performance logs

`infernik logs` prints the path to the versioned JSON Lines file. It records model load time, time to first generated token, request duration, prompt and completion tokens, estimated decode rate, and process RAM/CPU samples. Available device metrics include PyTorch CUDA allocation and MPS allocation. Records carry session, request, and model identifiers, but no prompts, images, or generated text. The file remains local and is not rotated automatically in this build.

## Development

With Python 3.11 or newer, install the scaffold in editable mode and run its tests:

```shell
python -m pip install -e .
python -m unittest discover -s tests -v
```

See [PLAN.md](PLAN.md) for the shared architecture, parallel milestones, and release gates. See [AGENTS.md](AGENTS.md) for contributor guidance.
