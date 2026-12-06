"""Terminal administration for the account that owns the server state."""
from dataclasses import asdict
import json

from .server_state import ServerState
from .store import StoreError


def add_server_commands(cli):
    commands = cli.add_subparsers(dest="server_command", required=True)
    serve = commands.add_parser("serve", help="Start the authenticated gateway and model workers.")
    serve.add_argument("--port", type=int, default=8090)
    serve.add_argument("--public-origin", help="Public HTTPS origin served by Caddy.")
    serve.add_argument("--per-user", type=int, default=2, help="Maximum concurrent requests per principal.")
    serve.add_argument("--no-log-conversations", action="store_true")
    serve.add_argument("--log-max-mib", type=int)
    serve.add_argument("--log-retention-days", type=int)
    serve.add_argument("--log-max-archives", type=int)
    user = commands.add_parser("add-user", help="Create a user or service identity and print its bearer key once.")
    user.add_argument("name")
    user.add_argument("--admin", action="store_true", help="Allow all deployed models and read-only admin endpoints.")
    for action in ("rotate-key", "revoke-key"):
        commands.add_parser(action).add_argument("name")
    for action in ("grant", "deny"):
        parser = commands.add_parser(action)
        parser.add_argument("name")
        parser.add_argument("model")
    deploy = commands.add_parser("deploy", help="Set model placement for the next server start.")
    deploy.add_argument("model")
    deploy.add_argument("--device", default="cpu", help="cpu, mps, cuda:N or a CUDA group such as cuda:0,1.")
    deploy.add_argument("--threads", type=int, default=4, help="Intra-op CPU threads for this worker.")
    commands.add_parser("undeploy").add_argument("model")
    for action in ("users", "deployments", "usage", "audit", "home"):
        commands.add_parser(action)


def run_server(args):
    state = ServerState(args.home)
    action = args.server_command
    if action == "add-user":
        print(state.issue(args.name, admin=args.admin))
    elif action == "rotate-key":
        print(state.issue(args.name, rotate=True))
    elif action == "revoke-key":
        state.revoke(args.name)
    elif action in ("grant", "deny"):
        state.grant(args.name, args.model, action == "grant")
    elif action == "deploy":
        state.deploy(args.model, args.device, args.threads)
    elif action == "undeploy":
        state.undeploy(args.model)
    elif action == "home":
        print(state.home)
    elif action == "serve":
        from .gateway import Gateway
        from .transcripts import TranscriptPolicy
        if not 1 <= args.port <= 65535:
            raise StoreError("Server port must be between 1 and 65535.")
        settings = state.store.settings()
        policy = None
        if not args.no_log_conversations:
            limits = [getattr(args, key) if getattr(args, key) is not None else getattr(settings, key)
                      for key in ("log_max_mib", "log_retention_days", "log_max_archives")]
            policy = TranscriptPolicy(limits[0] * 1024 * 1024, *limits[1:])
        with state.gateway_lock(), Gateway(args.port, state, policy, public_origin=args.public_origin,
                                           max_tokens=settings.max_tokens, per_user=args.per_user) as server:
            url = server.public_origin or f"http://127.0.0.1:{server.server_port}"
            print(f"Infernik Server at {url}/ (conversation logging {'on' if policy else 'off'})", flush=True)
            server.serve_forever()
    else:
        result = {"users": state.principals, "deployments": lambda: [asdict(item) for item in state.deployments()],
                  "usage": state.report, "audit": state.audit}[action]()
        print(json.dumps(result, indent=2))
    return 0
