"""Infernik's lightweight command-line entry point."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import sys

from .store import ModelSpec, Store, StoreError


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
    for command in (fetch, local):
        command.add_argument("--name", required=True, help="Local model alias")
        command.add_argument("--task", choices=("text", "vision"), default="text")
        command.add_argument("--storage", type=Path, help="Override storage root for this model")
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
    prompt.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    prompt.add_argument("--max-tokens", type=int, default=128)
    serve = commands.add_parser("serve", help="Serve browser chat and a local OpenAI-compatible API.")
    serve.add_argument("name")
    serve.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--open", action="store_true", help="Open browser chat after loading the model.")
    commands.add_parser("logs", help="Print the path to the JSONL inference log.")
    return cli


def print_move(store, name, directory, *, placement="override"):
    model, leftover = store.move(name, directory, placement=placement)
    print(f"{name}\t{model.path}")
    if leftover is not None:
        print(f"Previous copy needs manual cleanup: {leftover}", file=sys.stderr)


def run(args):
    store = Store(args.home)
    if args.command == "list":
        items = store.list()
        if args.json:
            print(json.dumps([dict(asdict(item.spec), path=str(item.path)) for item in items], indent=2))
        else:
            for item in items:
                print(f"{item.spec.alias}\t{item.spec.task}\t{item.spec.source}\t{item.path}")
    elif args.command == "import":
        directory = args.directory.resolve()
        spec = ModelSpec(args.name, "local", str(directory), "local", args.task)
        print(store.install(spec, directory, args.storage).path)
    elif args.command == "pull":
        from .sources import pull
        print(pull(store, args.name, args.reference, args.task, args.revision, args.storage).path)
    elif args.command == "move":
        print_move(store, args.name, args.directory)
    elif args.command == "run":
        from contextlib import closing
        from .session import open_session
        with open_session(store, args.name, args.device) as session:
            print(f"Loaded {args.name} on {session.worker.device}", file=sys.stderr)
            messages = [{"role": "user", "content": args.prompt}]
            with closing(session.stream(messages, args.max_tokens)) as events:
                for event in events:
                    if isinstance(event, str):
                        print(event, end="", flush=True)
            print()
    elif args.command == "logs":
        print(store.home / "logs" / "inference.jsonl")
    elif args.command == "serve":
        import webbrowser
        from .http import LocalServer
        from .session import open_session
        with open_session(store, args.name, args.device) as session, LocalServer(args.port, session) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"Infernik · {args.name} on {session.worker.device} · {url}", flush=True)
            if args.open:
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
