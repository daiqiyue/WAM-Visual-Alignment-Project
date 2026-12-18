"""Create a new run root. External assets are never copied into the submission."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = HERE / "protocol"
LINKS = ["phase1/assets", "phase1/vendor", "alignment/assets", "alignment/vendor",
         "alignment/env_overlay", "phase1/envs/models"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(flag, name):
    if not flag:
        raise ValueError(name)


def prepare(workspace, dest, without_dinov3=False):
    require(not dest.exists(), f"Use a fresh output path. Already exists: {dest}")
    for folder in LINKS:
        require((workspace / folder).is_dir(), f"Missing dependency: {workspace / folder}")
    for f in ["phase1/envs/models/bin/python", "phase1/vendor/DiT4DiT/DiT4DiT",
              "phase1/vendor/LIBERO/libero", "alignment/vendor/LIBERO-plus/libero",
              "alignment/vendor/S-VAM/Depth-Anything-3/src", "alignment/assets/libero_plus",
              "phase1/assets/nvidia/Cosmos-Predict2.5-2B", "alignment/assets/depth-anything/DA3NESTED-GIANT-LARGE",
              "alignment/assets/facebook/dinov2-with-registers-base/model.safetensors",
              "alignment/assets/facebook/dinov3-vitb16-pretrain-lvd1689m/model.safetensors"]:
        if without_dinov3 and "dinov3-" in f:
            continue
        require((workspace / f).exists(), f"Missing asset: {f}")
    c0 = json.loads((CFG / "C0.json").read_text())
    for asset in c0["robot_assets"]:
        src = workspace / asset["local_path"]
        require(src.stat().st_size == asset["actual_bytes"], f"Size mismatch: {src}")
        asset["local_path"] = str(dest / asset["local_path"])
    for lock in ("formal_config_v3", "formal_evaluator_lock_v3"):
        for name, expected in json.loads((CFG / (lock + ".json")).read_text())["source_sha256"].items():
            if name in {"formal_plan.py", "complete_formal_training.py"} or name.endswith(".sbatch"):
                continue  # No legacy scheduler drivers.
            require(digest(HERE / "alignment/v3" / name) == expected, f"Source mismatch: {name}")
    require(HERE.parent not in dest.parents, "Place the run outside the submitted project")
    for folder in LINKS:
        require((workspace / folder).resolve() not in dest.parents, "Use a separate run directory")
    dest.mkdir(parents=True)
    for folder in ["alignment", "phase1", "protocol"]:
        shutil.copytree(HERE / folder, dest / folder, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ["run.sh", "rollout.py", "verify_data.py"]:
        shutil.copyfile(HERE / name, dest / name)
    for folder in LINKS:
        target = dest / folder
        target.parent.mkdir(exist_ok=True, parents=True)
        target.symlink_to(workspace / folder, target_is_directory=True)
    for folder in ["phase1/configs/libero", "alignment/configs/libero_plus"]:
        config = dest / folder / "config.yaml"
        config.write_text(config.read_text().replace("__RUN_ROOT__", str(dest)))
    for f in CFG.glob("*_v3.json"):
        # Archive-only locks for the old cohort stay under protocol/.
        if f.stem not in ["formal_training_complete_v3", "formal_evaluator_lock_v3"]:
            shutil.copyfile(f, dest / f.name)
    (dest / "alignment/evidence").mkdir()
    (dest / "alignment/v3/evidence").mkdir()
    (dest / "alignment/configs/C0.json").write_text(json.dumps(c0, indent=2))
    print(f"Fresh run directory: {dest}")
    print("Run bash run.sh check from there before requesting a GPU.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace", type=Path, help="Prepared asset, vendor and environment root")
    p.add_argument("dest", type=Path, help="New writable output tree")
    p.add_argument("--without-dinov3", action="store_true", help="Skip Robust-WAM teacher check")
    args = p.parse_args()
    prepare(args.workspace.resolve(), args.dest.resolve(), args.without_dinov3)
