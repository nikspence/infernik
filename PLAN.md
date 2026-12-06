# Infernik development plan

## Product boundary

One Python project, two entry points to the same model runner. The personal edition is a local developer utility. Infernik Server is a shared inference service, starting on one host. Hugging Face and ModelScope are model sources, not execution backends. A local directory is a third source. The first runtime is Transformers.

## Shared core

1. Define a versioned model specification with a local alias, source and repository or path, requested and resolved revision, runtime, and explicit load and generation settings. Store no credentials in the specification. The same specification should deploy on another host with compatible hardware.
2. Implement source adapters that resolve and fetch snapshots, report progress, and return local paths. Reuse provider caches where practical. Distinguish missing cached files, denied access, and unsupported checkpoints. Offline mode must never download.
3. Put inference behind a worker interface covering start, readiness, stream, cancellation, usage, and stop. First evaluate supervising `transformers serve` against local snapshots. Validate lifecycle, cancellation, and usage before committing to it. Use fake workers in routine tests.
4. Start with vetted text chat checkpoints using safetensors and built-in architectures. Record exact tested model revisions, runtime versions, and hardware. Treat CPU and a Windows CUDA smoke test as early targets, not compatibility promises.

## Parallel first milestones

| Track | First usable slice | Acceptance test |
|---|---|---|
| Personal | `pull`, `list`, `run`, `ps`, `stop`, and a loopback OpenAI-compatible chat endpoint | Pull a supported checkpoint from each hub, then run from cache with networking disabled and stream a response to an existing client. Stopping a worker releases its resources. |
| Server | Private workers behind an authenticated gateway, admin-managed users and service keys, model allowlists, and a usage report | Deploy a model specification made locally. One user can stream and another is denied before dispatch. A completed request is attributable to the right user, model revision, and request ID. |

Begin both tracks with a fake backend against the shared contracts. Integrate the first real runtime once the contracts work on both sides. Validate stream cancellation and usage on disconnects. Missing token counts should be recorded as unknown, not zero. Keep request metadata and token totals by default, not prompt or response bodies.

Next, add per-principal concurrency and usage limits, key rotation and revocation, admin audit history, and usage export. Defer billing, multi-node scheduling, additional modalities, and alternative runtimes until the single-host flows are reliable. Evaluate vLLM separately if throughput or multi-GPU needs justify it.

## Release plan

- GitHub repository: `nikspence/infernik`. PyPI project: `infernik`. Start with one distribution and keep server dependencies optional if practical.
- Choose the license before public release. Add CI for offline tests and validate wheel and source builds. Smoke-test the installed wheel in a clean environment.
- PyPI Trusted Publisher setup is user-confirmed for `nikspence/infernik` and `release.yml`. The workflow is not in this checkout yet. Add `.github/workflows/release.yml` and match the environment in the PyPI configuration if one was set.
- Publish a tagged prerelease only after at least one documented real inference path works. Verify the GitHub release and install the exact published version from PyPI.
