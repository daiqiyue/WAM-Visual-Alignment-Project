"""Fetch the project inputs into an independent workspace. Never launch GPU work."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "setup/resources.json").read_text())
PLUS = "Sylvest/LIBERO-plus"
DINO3 = "facebook/dinov3-vitb16-pretrain-lvd1689m"
MARKER = ".dml-inputs-v1"


def require(value, detail):
    if not value:
        raise RuntimeError(str(detail))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def items(repo):
    if "files" in repo:
        return repo["files"]
    lines = (ROOT / repo["sha_file"]).read_text().splitlines()
    return [dict(name=name, sha256=h) for h, name in (s.split("  ", 1) for s in lines)]


def setup_root(base):
    require(ROOT != base and ROOT not in base.parents, "Use a separate workspace outside the ZIP.")
    base.mkdir(parents=True, exist_ok=True)
    marker = base / MARKER
    if not marker.exists():
        allowed = {base / "phase1", base / "phase1/envs", base / "phase1/envs/models"}
        for folder in (base, base / "phase1", base / "phase1/envs"):
            if folder.exists():
                require(not folder.is_symlink() and set(folder.iterdir()) <= allowed,
                        "Use a fresh workspace. Only the new phase1/envs/models venv may exist.")
        marker.write_text("DML external inputs only\n")
    (base / "alignment/env_overlay").mkdir(exist_ok=True, parents=True)


def code(base, offline):
    for rel, spec in MANIFEST["vendors"].items():
        dest = base / rel
        pin = spec["commit"]
        if not dest.exists() and not offline:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                repo = Path(tmp) / "checkout"
                subprocess.run(["git", "init", "-q", str(repo)], check=True)
                for args in [["remote", "add", "origin", spec["url"]],
                             ["fetch", "--depth=1", "origin", pin], ["checkout", "-q", "--detach", pin]]:
                    subprocess.run(["git", "-C", str(repo), *args], check=True)
                repo.rename(dest)
        require((dest / ".git").exists(), f"Missing checkout {dest}")
        head = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True)
        require(head.strip() == pin, f"Unexpected commit at {dest}. Existing code was left intact.")
        print(f"OK {rel}  {pin[:12]}", flush=True)


def fetch(base, name, spec, offline):
    dest = base / spec["folder"] / name
    rows = items(spec)
    for i, entry in enumerate(rows, 1):
        filename = entry["name"]
        path = dest / filename
        if not path.exists() and not offline:
            from huggingface_hub import hf_hub_download
            try:
                hf_hub_download(repo_id=name, revision=spec["revision"], repo_type=spec["type"],
                                filename=filename, local_dir=str(dest))
            except Exception as exc:
                raise RuntimeError(f"{name}/{filename} could not be downloaded ({type(exc).__name__}). "
                                   "Check access, free space and connectivity, then rerun.") from None
        require(path.is_file(), f"Missing {path}")
        require(("size" not in entry or path.stat().st_size == entry["size"]) and sha(path) == entry["sha256"],
                f"SHA-256 or size mismatch at {path}. Preserve it for diagnosis and use a fresh target.")
        if i % 100 == 0:
            print(f"  {name}  {i}/{len(rows)} verified", flush=True)
    print(f"OK {name}  {len(rows)} files", flush=True)
    return dest


def install_plus(base, archive, offline):
    """Extract only assets/ members from the already hash-checked official archive."""
    original = base / "phase1/vendor/LIBERO/libero/libero/assets"
    link = base / "alignment/vendor/LIBERO-plus/libero/libero/assets"
    target = base / "alignment/assets/libero_plus"
    require(original.is_dir() and link.parent.is_dir(), "Run the code stage first.")
    if not offline and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            folder = Path(tmp) / "libero_plus"
            folder.mkdir()
            count = 0
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    parts = PurePosixPath(info.filename).parts
                    if info.is_dir() or "assets" not in parts or "__MACOSX" in parts:
                        continue
                    tail = parts[parts.index("assets") + 1:]
                    require(tail and ".." not in tail and "/" not in tail, "Unsafe archive member")
                    dest = folder.joinpath(*tail)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as stream, dest.open("xb") as sink:
                        shutil.copyfileobj(stream, sink, 1 << 20)
                    count += 1
            require(count and (folder / "scenes").is_dir(), "Unexpected assets.zip layout")
            # Fill only missing clean objects. Never override a Plus resource.
            for p in original.rglob("*"):
                out = folder / p.relative_to(original)
                if p.is_file() and not out.exists():
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.symlink_to(p)
            (folder / ".dml-extracted").write_text(str(count))
            folder.rename(target)
    require((target / ".dml-extracted").is_file(), f"No verified Plus extraction at {target}")
    if not offline and not link.exists() and not link.is_symlink():
        link.symlink_to(target, target_is_directory=True)
    require(link.is_dir() and link.resolve() == target.resolve(), f"Check Plus assets link at {link}")
    print("OK LIBERO-Plus simulator assets")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["plan", "code", "models", "data", "plus", "all", "verify"])
    p.add_argument("workspace", type=Path, nargs="?")
    p.add_argument("--without-dinov3", action="store_true", help="Skip the Robust-WAM teacher")
    a = p.parse_args()
    repos = {k: v for k, v in MANIFEST["repos"].items() if not (a.without_dinov3 and k == DINO3)}
    if a.step == "plan":
        total = 0
        for name, spec in repos.items():
            rows = items(spec)
            size = spec.get("bytes") or sum(r["size"] for r in rows)
            total += size
            print(f"{name:50} {len(rows):4}  {size/1e9:7.3f} GB  {spec['revision']}")
        print(f"Total Hub payload {total/1e9:.2f} GB before extraction, code, environment and outputs.")
        return
    if not a.workspace:
        p.error("Provide the new workspace directory")
    base = a.workspace.resolve()
    offline = a.step == "verify"
    if not offline:
        setup_root(base)
    if a.step in ("verify", "all", "code"):
        code(base, offline)
    for name, spec in repos.items():
        group = "plus" if name == PLUS else ("models" if spec["type"] == "model" else "data")
        if a.step not in (group, "verify", "all"):
            continue
        dest = fetch(base, name, spec, offline)
        if name == PLUS:
            install_plus(base, dest / "assets.zip", offline)


if __name__ == "__main__":
    main()
