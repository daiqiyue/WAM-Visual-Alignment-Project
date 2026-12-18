#!/usr/bin/env python3
"""Pin exact inventoried assets, budget before download, verify LFS digests."""
import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import shutil
import subprocess
import threading
import time
import os
import urllib.error
import urllib.request
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOCK = threading.Lock()


class RepositoryRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        redirected = super().redirect_request(request, fp, code, message, headers, newurl)
        if redirected is not None and urllib.parse.urlsplit(request.full_url).netloc != urllib.parse.urlsplit(newurl).netloc:
            redirected.remove_header("Authorization")
        return redirected


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def record(argv):
    with LOCK, (ROOT / "evidence/commands.jsonl").open("a") as out:
        out.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "argv": argv}) + "\n")


def plan():
    inventory = json.loads((ROOT / "evidence/hf_inventory.json").read_text())
    selected = []
    for repo in inventory:
        rid = repo["repo_id"]
        if "error" in repo:
            raise RuntimeError(f"Incomplete inventory: {rid}: {repo['error']}")
        for f in repo["files"]:
            name = f["rfilename"]
            component = None
            if rid == "l1ziang/lightwam-checkpoints" and name.startswith("lightwam_libero_10/"):
                component = "robot_adaptation" if name.endswith(".pt") else "robot_config"
            elif rid == "Wan-AI/Wan2.1-T2V-1.3B":
                if name in {"config.json", "diffusion_pytorch_model.safetensors", "Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth"} or name.startswith("google/umt5-xxl/"):
                    component = "text" if "t5" in name else ("vae" if "VAE" in name else "base_transformer")
            elif rid == "mondo-robotics/dit4dit-model" and name.startswith("dit4dit_libero/"):
                component = "robot_adaptation" if name.endswith(".pt") else "robot_config"
            elif rid == "nvidia/Cosmos-Predict2.5-2B":
                if name == "model_index.json" or name.startswith(("scheduler/", "text_encoder/", "tokenizer/", "transformer/", "vae/")):
                    component = name.split("/")[0]
            elif rid == "IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot" and name.startswith("meta/"):
                component = "data_metadata"
            if component:
                selected.append({"repo_id": rid, "repo_type": repo["repo_type"], "revision": repo["revision"], "requested_revision": repo["requested_revision"], "file": name, "component": component, "download_bytes": f["size"], "expected_sha256": f.get("lfs", {}).get("sha256"), "local_path": str(ROOT / "assets" / rid / name), "status": "planned"})
    code = {}
    for name in ("Light-WAM", "DiT4DiT", "LIBERO"):
        argv = ["git", "-C", str(ROOT / "vendor" / name), "rev-parse", "HEAD"]
        record(argv)
        code[name] = subprocess.check_output(argv, text=True).strip()
    manifest = {"schema_version": 1, "code_commits": code, "training_scope": {
        "lightwam": {"scope": "libero_10", "evidence": ["evidence/lightwam-checkpoints/lightwam_libero_10/config.yaml:data.train.dataset_dirs", "vendor/Light-WAM/scripts/train_libero_10.sh"]},
        "dit4dit": {"scope": "libero_all (spatial, object, goal, 10)", "evidence": ["evidence/dit4dit-model/dit4dit_libero/config.yaml:datasets.vla_data.data_mix"], "selection_limitation": "Bounded search did not establish a publicly downloadable Predict2.5-2B checkpoint trained exclusively on LIBERO-10."}},
        "budget": {"project_bytes": 120_000_000_000, "reserve_bytes": 20_000_000_000, "environment_temporary_output_allowance_bytes": 24_000_000_000, "planned_asset_bytes": sum(f["download_bytes"] for f in selected)}, "assets": selected}
    total = manifest["budget"]["planned_asset_bytes"] + 24_000_000_000
    if total > 100_000_000_000 or shutil.disk_usage(ROOT).free < total + 20_000_000_000:
        raise RuntimeError(f"Download budget exceeded: {total} bytes")
    write_json(ROOT / "asset_manifest.json", manifest)
    print(json.dumps(manifest["budget"], indent=2), flush=True)
    return manifest


def download_one(asset):
    path = pathlib.Path(asset["local_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    started = time.monotonic()
    try:
        if not path.exists() or path.stat().st_size != asset["download_bytes"]:
            prefix = "datasets/" if asset["repo_type"] == "dataset" else ""
            url = f"https://huggingface.co/{prefix}{asset['repo_id']}/resolve/{asset['revision']}/{asset['file']}"
            record(["HTTP_GET_RESUME", url, str(partial)])
            token = os.environ.get("HF_TOKEN")
            if not token:
                for token_path in [pathlib.Path(os.environ.get("HF_HOME", str(pathlib.Path.home()/".cache/huggingface"))) / "token", pathlib.Path.home()/".cache/huggingface/token"]:
                    if token_path.is_file():
                        token = token_path.read_text().strip()
                        break
            for attempt in range(4):
                offset = partial.stat().st_size if partial.exists() else 0
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                if token:
                    headers["Authorization"] = "Bearer " + token
                try:
                    request = urllib.request.Request(url, headers=headers)
                    with urllib.request.build_opener(RepositoryRedirect()).open(request, timeout=120) as response:
                        if offset and response.status != 206:
                            raise RuntimeError("Server did not honor resume Range")
                        with partial.open("ab" if offset else "wb") as dest:
                            while True:
                                chunk = response.read(1024 * 1024)
                                if not chunk:
                                    break
                                dest.write(chunk)
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code in (401, 403):
                        raise RuntimeError(f"HTTP {exc.code}: existing HF credential lacks required repository access") from None
                    if attempt == 3:
                        raise
                except OSError as exc:
                    print("resume_error", asset["file"], "attempt", attempt + 1, "errno", exc.errno, type(exc).__name__, flush=True)
                    if attempt == 3:
                        raise
                time.sleep(2)
            if partial.stat().st_size != asset["download_bytes"]:
                raise RuntimeError("Downloaded size differs from pinned inventory")
            partial.replace(path)
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(block)
        asset["actual_sha256"] = digest.hexdigest()
        expected = asset.get("expected_sha256")
        if expected and digest.hexdigest() != expected:
            raise RuntimeError("LFS SHA256 mismatch")
        asset.update(status="verified", actual_bytes=path.stat().st_size, allocated_bytes=path.stat().st_blocks * 512)
        asset.pop("error", None)
    except Exception as exc:
        asset.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    asset["elapsed_s"] = time.monotonic() - started
    print(asset["status"], asset["repo_id"], asset["file"], flush=True)
    return asset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--repo", default=None)
    args = parser.parse_args()
    manifest_path = ROOT / "asset_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else plan()
    for a in manifest["assets"]:
        # A copied manifest is a lockfile, not proof that files exist on this host.
        a["local_path"] = str(ROOT / "assets" / a["repo_id"] / a["file"])
        path = pathlib.Path(a["local_path"])
        if a["status"] == "verified" and (not path.is_file() or path.stat().st_size != a["download_bytes"]):
            a["status"] = "planned"
    if args.download:
        # Two streams; partial files replace targets atomically without duplicate caches.
        items = [a for a in manifest["assets"] if (not args.metadata_only or a["download_bytes"] < 1_000_000) and (not args.repo or a["repo_id"] == args.repo) and a["status"] != "verified"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for result in pool.map(download_one, items):
                with LOCK:
                    write_json(manifest_path, manifest)
        if any(a["status"] == "failed" for a in items):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
