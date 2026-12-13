"""Infernik's lightweight command-line entry point."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys

from .store import Store, StoreError
from .model_management import apply, models
from .gguf_options import CHOICES, FIELDS, LIMITS


def gguf_arguments(command):
    for key in LIMITS:
        command.add_argument("--" + key.replace("_", "-"), type=int)
    for key, choices in CHOICES.items():
        command.add_argument("--" + key.replace("_", "-"), choices=sorted(choices))


def gguf_changes(args):
    changes = {key: getattr(args, key) for key in sorted(FIELDS) if getattr(args, key, None) is not None}
    for key in getattr(args, "reset", ()):
        if key in changes:
            raise StoreError(f"Cannot set and reset {key} in the same command.")
        changes[key] = None
    return changes


def parser():
    cli = argparse.ArgumentParser(prog="infernik", description="Run local Transformers checkpoints.")
    cli.add_argument("--home", help="Set the Infernik registry and logs directory for this invocation.")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List installed models.").add_argument("--json", action="store_true")
    fetch = commands.add_parser("pull", help="Download and install a pinned hub snapshot.")
    fetch.add_argument("reference", help="hf:owner/repo or modelscope:owner/repo")
    fetch.add_argument("--revision", help="Hub branch, tag or commit")
    local = commands.add_parser("import", help="Install a managed copy of a local checkpoint.")
    local.add_argument("directory", type=Path)
    register = commands.add_parser("register", help="Use a local checkpoint in place without copying files.")
    register.add_argument("directory", type=Path)
    commands.add_parser("unregister", help="Remove an in-place registration without touching the files.").add_argument("name")
    remove = commands.add_parser("remove", help="Remove a reference or delete an Infernik-managed copy.")
    remove.add_argument("name")
    remove.add_argument("--yes", action="store_true", help="Confirm deletion of a managed copy.")
    for command in (fetch, local, register):
        command.add_argument("--name", required=True, help="Local model alias")
        command.add_argument("--task", choices=("text", "vision"), default="text")
        command.add_argument("--decision-profile", help="Transformers decision profile (jev-vision or a TOML file).")
    profile = commands.add_parser("decision-profile", help="Set or disable the decision profile for an installed model.")
    profile.add_argument("name")
    profile.add_argument("profile", help="jev-vision, a TOML file, or none")
    for command in (fetch, local):
        command.add_argument("--storage", type=Path, help="Override storage root for this model")
    for command in (local, register):
        command.add_argument("--mmproj", type=Path, help="Explicit GGUF vision projector next to the model file.")
        command.add_argument("--draft", type=Path, help="DSpark draft GGUF next to the model file.")
        gguf_arguments(command)
    gguf = commands.add_parser("configure-gguf", help="Inspect or change model-specific llama-server settings.")
    gguf.add_argument("name")
    gguf.add_argument("--reset", action="append", default=[], choices=sorted(FIELDS),
                      help="Remove a saved override and inherit the default. Repeat to reset multiple settings.")
    gguf_arguments(gguf)
    transformers = commands.add_parser("configure-transformers", help="Inspect or change model-specific Transformers settings.")
    transformers.add_argument("name")
    transformers.add_argument("--use-hub-kernels", action=argparse.BooleanOptionalAction, default=None,
                              help="Allow optional kernel code from the Hugging Face Hub for this model.")
    modelfile = commands.add_parser("modelfile", help="Preview, register, or import a local Ollama Modelfile.")
    modelfile.add_argument("path", type=Path)
    modelfile.add_argument("--name", required=True)
    mode = modelfile.add_mutually_exclusive_group()
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--import", action="store_true", dest="import_model")
    modelfile.add_argument("--storage", type=Path, help="Override storage root for a managed import.")
    modelfile.add_argument("--accept-unsupported", action="store_true",
                           help="Proceed without applying the directives shown as unsupported.")
    move = commands.add_parser("move", help="Verify and relocate an installed model.")
    move.add_argument("name")
    move.add_argument("directory", type=Path)
    storage = commands.add_parser("storage", help="Show or change the default install directory.")
    storage.add_argument("directory", type=Path, nargs="?")
    migration = storage.add_mutually_exclusive_group()
    migration.add_argument("--move-existing", action="store_true", help="Also relocate existing default-managed models")
    migration.add_argument("--preview", action="store_true", help="Show the moves without changing settings")
    prompt = commands.add_parser("run", help="Run a local model against a prompt.")
    prompt.add_argument("name")
    prompt.add_argument("prompt")
    prompt.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    prompt.add_argument("--max-tokens", type=int)
    serve = commands.add_parser("serve", help="Serve browser chat and a local OpenAI-compatible API.")
    serve.add_argument("name", nargs="?", help="Override the configured default model.")
    serve.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    serve.add_argument("--port", type=int)
    serve.add_argument("--open", action=argparse.BooleanOptionalAction, default=None,
                       help="Override whether to open browser chat after loading the model.")
    settings = commands.add_parser("settings", help="Open web settings without starting a model.")
    settings.add_argument("--port", type=int)
    settings.add_argument("--open", action="store_true")
    for command in (prompt, serve):
        command.add_argument("--log-conversations", action=argparse.BooleanOptionalAction, default=None,
                             help="Override whether to persist prompts, images, and replies locally.")
        command.add_argument("--log-max-mib", type=int, help="Conversation log rotation size in MiB (default 64).")
        command.add_argument("--log-retention-days", type=int, help="Conversation log retention in days (default 30).")
        command.add_argument("--log-max-archives", type=int, help="Maximum rotated conversation logs (default 10).")
    logs = commands.add_parser("logs", help="Print the path to a local JSONL log.")
    logs.add_argument("--conversations", action="store_true", help="Print the conversation log path.")
    from .server_cli import add_server_commands
    add_server_commands(commands.add_parser("server", help="Administer or start the multi-user server."))
    return cli


def print_models(items):
    if not items:
        print("No models installed.")
        return
    rows = [("NAME", "TASK", "BACKEND", "PLACEMENT", "PATH")]
    rows.extend((item.spec.alias, item.spec.task, item.spec.backend, item.placement, str(item.path))
                for item in items)
    widths = [max(map(len, column)) for column in zip(*rows)]
    for row in rows:
        fields = [value.ljust(width) for value, width in zip(row[:-1], widths)]
        print("  ".join([*fields, row[-1]]))


def print_move(store, name, directory, *, placement="override"):
    model, leftover = store.move(name, directory, placement=placement)
    print(f"{name}\t{model.path}")
    if leftover is not None:
        print(f"Previous copy needs manual cleanup: {leftover}", file=sys.stderr)


def run(args):
    if args.command == "server":
        from .server_cli import run_server
        return run_server(args)
    store = Store(args.home)
    policy = None
    if args.command in ("run", "serve"):
        from dataclasses import replace
        saved = store.settings()
        keys = ("log_conversations", "log_max_mib", "log_retention_days", "log_max_archives", "device")
        overrides = {key: getattr(args, key) for key in keys if getattr(args, key) is not None}
        if args.command == "serve":
            overrides.update({key: value for key, value in {"port": args.port, "open_browser": args.open}.items()
                              if value is not None})
        elif args.max_tokens is not None:
            overrides["max_tokens"] = args.max_tokens
        effective = replace(saved, **overrides)
        policy = effective.transcript_policy()
    if args.command == "list":
        if args.json:
            print(json.dumps(models(store), indent=2))
        else:
            print_models(store.list())
    elif args.command == "import":
        print(apply(store, "import", alias=args.name, source=args.directory, task=args.task, projector=args.mmproj,
                    storage=args.storage, decision_profile=args.decision_profile, draft=args.draft,
                    gguf_options=gguf_changes(args))["path"])
    elif args.command == "pull":
        print(apply(store, "pull", alias=args.name, source=args.reference, task=args.task, revision=args.revision,
                    storage=args.storage, decision_profile=args.decision_profile)["path"])
    elif args.command == "register":
        print(apply(store, "register", alias=args.name, source=args.directory, task=args.task,
                    projector=args.mmproj, decision_profile=args.decision_profile, draft=args.draft,
                    gguf_options=gguf_changes(args))["path"])
    elif args.command == "configure-gguf":
        changes = gguf_changes(args)
        if changes:
            result = apply(store, "configure-gguf", alias=args.name, gguf_options=changes)["settings"]
        else:
            from .gguf_options import decode
            spec = store.get(args.name).spec
            if spec.backend != "gguf":
                raise StoreError("Only GGUF models have llama-server settings.")
            result = decode(spec.gguf_options)
        print(json.dumps(result, indent=2))
    elif args.command == "configure-transformers":
        if args.use_hub_kernels is None:
            spec = store.get(args.name).spec
            if spec.backend != "transformers":
                raise StoreError("Hub kernels are only available for Transformers models.")
            settings = {"use_hub_kernels": spec.use_hub_kernels}
        else:
            settings = apply(store, "configure-transformers", alias=args.name,
                             use_hub_kernels=args.use_hub_kernels)["settings"]
        print(json.dumps(settings, indent=2))
    elif args.command == "modelfile":
        preview = apply(store, "preview-modelfile", alias=args.name, source=args.path)["preview"]
        print(json.dumps(preview, indent=2))
        if args.storage and not args.import_model:
            raise StoreError("--storage is only available with --import.")
        if args.register or args.import_model:
            operation = "register-modelfile" if args.register else "import-modelfile"
            result = apply(store, operation, alias=args.name, source=args.path, storage=args.storage,
                           review=preview["review"], confirmed=args.accept_unsupported)
            print(result["path"])
    elif args.command == "decision-profile":
        store.set_decision_profile(args.name, None if args.profile == "none" else args.profile)
    elif args.command == "unregister":
        store.unregister(args.name)
    elif args.command == "remove":
        leftover = apply(store, "remove", alias=args.name, confirmed=args.yes)["leftover"]
        if leftover:
            print(f"Previous copy needs manual cleanup: {leftover}", file=sys.stderr)
    elif args.command == "move":
        print_move(store, args.name, args.directory)
    elif args.command == "run":
        from contextlib import closing
        from .session import open_session
        with open_session(store, args.name, effective.device, policy) as session:
            print(f"Loaded {args.name} on {session.worker.device}", file=sys.stderr)
            messages = [{"role": "user", "content": args.prompt}]
            with closing(session.stream(messages, effective.max_tokens)) as events:
                for event in events:
                    if isinstance(event, str):
                        print(event, end="", flush=True)
            print()
    elif args.command == "logs":
        print(store.home / "logs" / ("conversations/chat.jsonl" if args.conversations else "inference.jsonl"))
    elif args.command == "settings":
        import webbrowser
        from .http import LocalServer
        saved = store.settings()
        with LocalServer(args.port if args.port is not None else saved.port, None, store) as server:
            url = f"http://127.0.0.1:{server.server_port}/#settings"
            print(url, flush=True)
            if args.open or saved.open_browser:
                webbrowser.open(url)
            server.serve_forever()
    elif args.command == "serve":
        import webbrowser
        from .http import LocalServer
        from .session import open_session
        name = args.name or effective.model
        if not name:
            raise StoreError("Specify a model to serve or set the default model in Settings.")
        with open_session(store, name, effective.device, policy) as session, LocalServer(
            effective.port, session, store, effective.max_tokens
        ) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"Infernik · {name} on {session.worker.device} · {url}", flush=True)
            if effective.open_browser:
                webbrowser.open(url)
            server.serve_forever()
    elif args.command == "storage":
        destination = args.directory.expanduser().resolve() if args.directory else store.default_root()
        pending = [item for item in store.list() if item.placement == "default" and item.path.parent != destination]
        if args.preview:
            print(f"Default target: {destination}")
            for item in pending:
                print(f"{item.spec.alias}\t{item.path}\t-> {destination}")
        else:
            print(store.set_default(destination) if args.directory else destination)
            errors = 0
            if args.move_existing:
                for item in pending:
                    try:
                        print_move(store, item.spec.alias, destination, placement="default")
                    except (StoreError, OSError) as exc:
                        print(f"{item.spec.alias}: {exc}", file=sys.stderr)
                        errors += 1
            return int(bool(errors))
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (RuntimeError, OSError, sqlite3.Error, ValueError) as exc:
        print(f"infernik: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
