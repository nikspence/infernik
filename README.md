# Infernik

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/infernik-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/infernik-light.svg">
  <img alt="Infernik logo" src="assets/infernik-light.svg" width="460">
</picture>

Infernik is a planned Ollama-style runner for compatible Transformers checkpoints from Hugging Face, ModelScope, or a local directory. Save a known-good model configuration, run it offline once downloaded, and connect an existing app through an OpenAI-compatible API.

- **Infernik** is the single-user CLI and local API. It manages downloads, cached models, and running workers without an account system.
- **Infernik Server** uses the same model definitions and worker code behind a shared gateway with permissions, usage accounting, and administration.

## Planned model storage

Models will live under the user profile by default (`~/.infernik/models`). You’ll be able to change the default, put individual models on different drives, and ask Infernik to move an installed model without downloading it again. In Infernik Server, the default is under the service account’s profile and only administrators can choose locations or move models.

## Status

Both Infernik and Infernik Server target Windows 11, Linux, and macOS. These are deployment targets, not tested platforms yet.

This is the initial Python scaffold. It has no inference commands or server yet. The intended GitHub repository is `nikspence/infernik` and the planned PyPI distribution and CLI are both named `infernik`. Nothing has been published.

## Development

With Python 3.11 or newer, install the scaffold in editable mode and run its tests:

```shell
python -m pip install -e .
python -m unittest discover -s tests -v
```

See [PLAN.md](PLAN.md) for the shared architecture, parallel milestones, and release gates. See [AGENTS.md](AGENTS.md) for contributor guidance.
