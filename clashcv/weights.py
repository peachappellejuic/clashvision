"""Download the pretrained models from the GitHub release."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO = "peachappellejuic/clashvision"
RELEASE = "v0.2.0"
BASE_URL = f"https://github.com/{REPO}/releases/download/{RELEASE}"
API_URL = f"https://api.github.com/repos/{REPO}"

# file -> (sha256, description)
WEIGHTS = {
    "best.pt": ("47842c016b2ee2a3f56ba8d99814443b4c8ff9b6f81b806a1ee7b3ab50c43851",
                "YOLOv8 arena detector, 398 classes, incl. evolutions and heroes"),
    "cards.pt": ("d6291ed57e6fd99584b7fd2cad399c1cd1b880a4263f8d1c680bcc396bd412fb",
                 "ResNet18 hand-card classifier, 178 classes"),
    # unzipped to weights/best_int8_openvino_model/ - ~3.5x faster detector on CPU
    "best_int8_openvino_model.zip": ("7cafee610d1b522ea4a961ed4a2ac58768703d104e355b905d154562ebb16c4d",
                                     "OpenVINO INT8 detector for fast live inference"),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _token() -> str | None:
    """GitHub token for private repos: $GITHUB_TOKEN, $GH_TOKEN, or `gh auth token`."""
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        return tok
    try:
        r = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _request(url: str, token: str | None, accept: str) -> urllib.request.Request:
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "clashcv"})
    if token:
        # unredirected: the asset download redirects to a signed storage URL that
        # rejects (and must not receive) the GitHub token
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


def _asset_urls(token: str) -> dict[str, str]:
    """name -> API download URL for each asset of the release (works for private repos)."""
    req = _request(f"{API_URL}/releases/tags/{RELEASE}", token, "application/vnd.github+json")
    with urllib.request.urlopen(req) as r:
        release = json.load(r)
    return {a["name"]: a["url"] for a in release.get("assets", [])}


def import_weights(source: Path, out: str | Path = "weights", force: bool = False) -> None:
    """Verify both PyTorch models before installing either. No network or model loading."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as staging:
        pending = []
        for name in ("best.pt", "cards.pt"):
            src, dst = source / name, out / name
            if not src.is_file():
                raise SystemExit(f"missing model file: {src}")
            tmp = Path(staging) / name
            shutil.copyfile(src, tmp)
            expected = WEIGHTS[name][0]
            actual = _sha256(tmp)
            if actual != expected:
                raise SystemExit(f"checksum mismatch for {src}: expected {expected}, got {actual}")
            if dst.exists():
                if dst.samefile(src) or _sha256(dst) == expected:
                    print(f"verified {dst}")
                    continue
                if not force:
                    raise SystemExit(f"{dst} differs from the release. Choose another --out or use --force")
            pending.append((tmp, dst))
        for tmp, dst in pending:
            tmp.replace(dst)
            print(f"installed {dst}")


def download(out: str | Path = "weights", force: bool = False) -> list[Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    token = _token()
    assets = None
    paths = []
    for name, (sha, desc) in WEIGHTS.items():
        dst = out / name
        if dst.exists() and not force and _sha256(dst) == sha:
            print(f"{dst} already up to date")
            paths.append(_unpack(dst))
            continue
        try:
            if token:
                if assets is None:
                    assets = _asset_urls(token)
                if name not in assets:
                    raise SystemExit(f"release {RELEASE} of {REPO} has no asset {name}")
                url, accept = assets[name], "application/octet-stream"
            else:
                url, accept = f"{BASE_URL}/{name}", "*/*"
            print(f"downloading {name} ({desc})")
            tmp = dst.with_suffix(dst.suffix + ".part")
            with urllib.request.urlopen(_request(url, token, accept)) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise SystemExit(f"HTTP 404: {REPO} release {RELEASE} or asset {name} is missing "
                                 "or inaccessible. Check release publication and access, or use "
                                 "--from-dir FOLDER with best.pt and cards.pt.") from None
            if e.code in (401, 403):
                hint = ("check that the token can read the repo" if token else
                        "if the repo is private, set GITHUB_TOKEN (or log in with `gh auth login`)")
                raise SystemExit(f"cannot download {name} from {REPO} release {RELEASE} "
                                 f"(HTTP {e.code}): {hint}") from None
            raise
        got = _sha256(tmp)
        if got != sha:
            tmp.unlink()
            raise SystemExit(f"checksum mismatch for {name}: expected {sha}, got {got}")
        tmp.replace(dst)
        print(f"  saved {dst}")
        paths.append(_unpack(dst, force=True))
    return paths


def _unpack(path: Path, force: bool = False) -> Path:
    """Extract model-folder zips next to themselves; returns the usable path."""
    if path.suffix != ".zip":
        return path
    folder = path.with_suffix("")
    if force or not folder.is_dir():
        with zipfile.ZipFile(path) as z:
            for m in z.namelist():  # refuse paths escaping the weights folder
                if Path(m).is_absolute() or ".." in Path(m).parts:
                    raise SystemExit(f"unsafe path in {path}: {m}")
            z.extractall(path.parent)
        print(f"  extracted {folder}")
    return folder
