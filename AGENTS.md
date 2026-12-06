# Working on Infernik

Read [README.md](README.md) and [PLAN.md](PLAN.md) before making architectural or release changes. Update the plan when a milestone or compatibility claim changes.

- Keep model sources, runtime workers, and user-facing interfaces separate. The personal CLI and team gateway must share model definitions and worker lifecycle code.
- Keep imports and CLI startup lightweight. Load optional hub and ML dependencies only where needed so packaging and core tests do not require a GPU.
- Keep hub credentials out of model definitions, logs, and checked-in fixtures. The team gateway authorizes access before dispatch and never exposes its workers directly.
- Default to built-in Transformers architectures and safetensors for the first release. Do not silently execute repository code or fall back to pickle weights.
- Keep routine tests offline and CPU-only. Use temporary directories and fake providers or workers. Report real checkpoint and GPU smoke tests separately, including the actual hardware and revisions tested.
- Run `python -m unittest discover -s tests -v` before handing off changes. Update the README when user-facing behavior changes. Do not present planned commands or hardware support as shipped.
