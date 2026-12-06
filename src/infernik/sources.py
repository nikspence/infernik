"""Hub adapters that materialize pinned snapshots without loading model code."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from urllib.parse import quote, urlencode
from urllib.request import urlopen

from .store import ModelSpec, StoreError, eligible


SHA = re.compile(r"[a-f0-9]{40}")
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
MODELSCOPE = "https://modelscope.cn"


def model_file(name):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?", name):
        return False
    path = PurePosixPath(name)
    return ".." not in path.parts and eligible(path)


def hf_download(repo, revision, directory):
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise StoreError("Install infernik[hub] for Hugging Face downloads.") from exc
    info = HfApi().model_info(repo, revision=revision or "main")
    if not info.sha or not SHA.fullmatch(info.sha):
        raise StoreError("Hugging Face did not provide a fixed commit.")
    names = [item.rfilename for item in info.siblings or [] if model_file(item.rfilename)]
    if not any(name.endswith(".safetensors") for name in names):
        raise StoreError("No supported safetensors weights were found.")
    snapshot_download(repo, revision=info.sha, local_dir=directory, allow_patterns=names)
    return info.sha


def modescope_api(repo, resource, **params):
    query = "?" + urlencode(params) if params else ""
    with urlopen(f"{MODELSCOPE}/api/v1/models/{repo}/{resource}{query}", timeout=60) as response:
        body = json.load(response)
    if body.get("Code") != 200:
        raise StoreError(f"ModelScope API rejected the {resource} request.")
    return body["Data"]


def modelscope_download(repo, revision, directory):
    revision = revision or "master"
    if not SHA.fullmatch(revision):
        refs = modescope_api(repo, "revisions")["RevisionMap"]
        revision = next((entry["Sha"] for group in ("Branches", "Tags")
                         for entry in refs.get(group, []) if entry["Revision"] == revision), "")
    if not SHA.fullmatch(revision):
        raise StoreError("ModelScope revision could not be resolved to a fixed commit.")
    files = modescope_api(repo, "repo/files", Revision=revision, Recursive="true")["Files"]
    selected = [item for item in files if item["Type"] == "blob" and model_file(item["Path"])]
    if not any(item["Path"].endswith(".safetensors") for item in selected):
        raise StoreError("No supported safetensors weights were found.")
    if shutil.disk_usage(directory).free < sum(int(item["Size"]) for item in selected):
        raise StoreError(f"Not enough free space in {directory}.")
    for item in selected:
        name = item["Path"]
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{MODELSCOPE}/models/{repo}/resolve/{revision}/{quote(name)}"
        with urlopen(url, timeout=60) as response, path.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        with path.open("rb") as data:
            checksum = hashlib.file_digest(data, "sha256").hexdigest()
        if path.stat().st_size != int(item["Size"]) or (item.get("Sha256") and checksum != item["Sha256"]):
            raise StoreError(f"ModelScope file failed verification: {name}")
    return revision


def pull(store, alias, reference, task, revision=None, root=None, *, decision_profile=None):
    from .decision_profiles import selected_profile
    # Download on the chosen volume. No use of the user's system temp directory.
    source, sep, repo = reference.partition(":")
    if not sep or source not in {"hf", "modelscope"} or not REPO.fullmatch(repo):
        raise StoreError("Use hf:owner/repository or modelscope:owner/repository.")
    if any(item.spec.alias == alias for item in store.list()):
        raise StoreError(f"Model '{alias}' already exists. Choose another alias.")
    profile = selected_profile(decision_profile)
    ModelSpec(alias, source, repo, "pending", task, decision_profile=profile)
    target = Path(root).expanduser().resolve() if root else store.default_root()
    target.mkdir(parents=True, exist_ok=True)
    download = hf_download if source == "hf" else modelscope_download
    with tempfile.TemporaryDirectory(prefix=".infernik-fetch-", dir=target) as directory:
        resolved = download(repo, revision, Path(directory))
        spec = ModelSpec(alias, source, repo, resolved, task, decision_profile=profile)
        return store.install(spec, directory, root)
