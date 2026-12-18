#!/usr/bin/env python3
"""Freeze cases BEFORE generation; recorded observations do not imply simulator state."""
import argparse
import hashlib
import json
import pathlib
import sys

from prepare_assets import ROOT, download_one, write_json

REPO = "IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot"


def select_data():
    repo = next(r for r in json.loads((ROOT / "evidence/hf_inventory.json").read_text()) if r["repo_id"] == REPO)
    data_root = ROOT / "assets" / REPO
    episodes = [json.loads(s) for s in (data_root / "meta/episodes.jsonl").read_text().splitlines()]
    tasks = [json.loads(s) for s in (data_root / "meta/tasks.jsonl").read_text().splitlines()]
    selected = []
    for task in tasks:
        episode = next(e for e in episodes if task["task"] in e["tasks"])
        selected.append(dict(task, **episode))
    assets = []
    files = {f["rfilename"]: f for f in repo["files"]}
    for ep in selected:
        idx = ep["episode_index"]
        names = [f"data/chunk-000/episode_{idx:06d}.parquet"]
        names += [f"videos/chunk-000/observation.images.{cam}/episode_{idx:06d}.mp4" for cam in ("image", "wrist_image")]
        for name in names:
            f = files[name]
            assets.append({"repo_id": REPO, "repo_type": "dataset", "revision": repo["revision"], "file": name, "component": "recorded_demo", "download_bytes": f["size"], "expected_sha256": f.get("lfs", {}).get("sha256"), "local_path": str(data_root / name), "status": "planned"})
    write_json(ROOT / "data_manifest.json", {"assets": assets, "episode_selection": selected, "selection_rule": "first metadata episode for each task; current frames 10,42,74; no quality filtering"})
    for a in assets:
        download_one(a)
        write_json(ROOT / "data_manifest.json", {"assets": assets, "episode_selection": selected})
    if any(a["status"] != "verified" for a in assets):
        raise RuntimeError("Some selected episode files could not be downloaded")


def extract():
    import av
    import numpy as np
    import pandas as pd
    from PIL import Image

    manifest = json.loads((ROOT / "data_manifest.json").read_text())
    source = ROOT / "assets" / REPO
    cases = []
    for ep in manifest["episode_selection"]:
        idx, task = ep["episode_index"], ep["task_index"]
        table = pd.read_parquet(source / f"data/chunk-000/episode_{idx:06d}.parquet")
        frames = {}
        for camera in ("image", "wrist_image"):
            with av.open(str(source / f"videos/chunk-000/observation.images.{camera}/episode_{idx:06d}.mp4")) as container:
                frames[camera] = np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video=0)])
            if len(frames[camera]) != len(table):
                raise RuntimeError(f"Video/table length mismatch in episode {idx}")
        for slot, t in enumerate((10, 42, 74)):
            if t + 32 >= len(table):
                raise RuntimeError("Preselected case lacks complete reference horizon; do not silently substitute")
            case_id = f"task{task:02d}_case{slot}"
            output = ROOT / "cases" / case_id
            output.mkdir(parents=True, exist_ok=True)
            paths = {}
            for camera in frames:
                path = output / (camera + ".png")
                Image.fromarray(frames[camera][t]).save(path)
                paths[camera] = str(path.relative_to(ROOT))
            # Reference stays in a separate artifact; wrappers receive only the current observation.
            np.savez_compressed(output / "reference.npz", **{k: v[t:t+33] for k, v in frames.items()})
            row = table.iloc[t]
            cases.append({"case_id": case_id, "task_id": task, "task_id_namespace": "IPEC metadata task_index (resolve by instruction for simulator)", "task_name": ep["task"], "instruction": ep["task"], "init_state_id": None, "initialization_seed": None, "generation_seed": 20261025 + task * 3 + slot, "current_time_index": t, "current_timestamp_s": float(row["timestamp"]), "cameras": paths, "camera_order": ["image", "wrist_image"], "color_format": "RGB", "image_orientation": "as recorded, no additional flip", "proprio": np.asarray(row["observation.state"]).tolist(), "simulator_versions": {"mujoco": "not declared by dataset metadata", "robosuite": "not declared by dataset metadata", "replay_verified": False}, "reference": {"source": REPO, "revision": next(a["revision"] for a in manifest["assets"]), "episode_index": idx, "current_index": t, "time_indices": list(range(t,t+33)), "fps": 20, "artifact": str((output/"reference.npz").relative_to(ROOT)), "kind": "recorded demonstration frames, no reconstructed simulator state"}})
    destination = ROOT / "cases.jsonl"
    text = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    if destination.exists() and destination.read_text() != text:
        raise RuntimeError("Refusing to alter an already frozen case list")
    destination.write_text(text)
    (ROOT / "evidence/cases.sha256").write_text(hashlib.sha256(text.encode()).hexdigest()+"\n")
    print(f"Frozen {len(cases)} cases", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if args.download:
        select_data()
    else:
        extract()
