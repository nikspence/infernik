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

Install the optional runtime with `python -m pip install -e ".[hub,runtime]"`, then use `infernik run example "Say hello"` to try an installed chat model. `--device cpu` forces CPU execution. `infernik logs` prints the location of the structured inference log.

## Development

With Python 3.11 or newer, install the scaffold in editable mode and run its tests:

```shell
python -m pip install -e .
python -m unittest discover -s tests -v
```

See [PLAN.md](PLAN.md) for the shared architecture, parallel milestones, and release gates. See [AGENTS.md](AGENTS.md) for contributor guidance.
