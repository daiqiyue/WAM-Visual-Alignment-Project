"""Recover the frozen native probe and compare DINOv2 on identical clean windows."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read

from . import measure


BASE = measure.BASE
PLAN = BASE / "recovery_plan.json"
DINO = ROOT / "alignment/assets/facebook/dinov2-with-registers-base"
SOURCES = ("native", "dinov2")
PREVIOUS = BASE / "GPU_7221318"


def freeze():
    assert not PLAN.exists()
    original = measure.checked()
    files = [Path(__file__), BASE / "RECOVER_GPU.sbatch", BASE / "AUDIT_RECOVERY_CPU.sbatch",
             measure.PLAN, DINO / "config.json", DINO / "model.safetensors",
             BASE / "extract-7221318.log", *(PREVIOUS / f"{s}.npz" for s in measure.SPLITS)]
    plan = dict(utc=now(), original=original["identity_sha256"], first_job=7221318,
                cause="old fingerprint selected by requires_grad; freeze changed selection before second hash",
                original_clean_only=True, original_window_order=True,
                comparison="same windows, cameras, 14x14 grids, 64 channels, fit and episode weighting",
                dino_preprocessing="local registered ViT-B/14, original RGB, 448 square bilinear, ImageNet normalization, "
                                   "drop CLS/registers, area pool 32x32 patches to 14x14, layer normalize, "
                                   "fixed projection, subtract spatial mean and per-patch L2 normalize",
                holdout_metrics="same signed v246 metrics and scopes for both encoders",
                sources={str(f): sha(f) for f in files})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print(plan["identity_sha256"], flush=True)


def checked():
    original, plan = measure.checked(), read(PLAN)
    assert plan["original"] == original["identity_sha256"] and plan["original_clean_only"]
    assert plan["identity_sha256"] == digest({k: v for k, v in plan.items() if k != "identity_sha256"})
    assert all(sha(path) == checksum for path, checksum in plan["sources"].items())
    return original, plan


def selected_hash(model, names):
    import torch

    value = sha256()
    matched = []
    for name, tensor in model.named_parameters():
        if name in names:
            value.update(name.encode())
            value.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            matched.append(name)
    assert set(matched) == names
    return value.hexdigest()


def teacher_grid(model, current, projection):
    import torch
    from torch.nn import functional as F

    rgb = np.stack([current.image, current.wrist_image])
    assert rgb.shape == (2, 256, 256, 3) and rgb.dtype == np.uint8
    rgb = torch.from_numpy(rgb).permute(0, 3, 1, 2).cuda().float() / 255
    rgb = F.interpolate(rgb, (448, 448), mode="bilinear", align_corners=False)
    rgb = (rgb - rgb.new_tensor([.485, .456, .406])[None, :, None, None]) / rgb.new_tensor(
        [.229, .224, .225])[None, :, None, None]
    hidden = model(pixel_values=rgb).last_hidden_state[:, 1 + model.config.num_register_tokens:]
    assert hidden.shape == (2, 1024, 768)
    pooled = F.interpolate(hidden.transpose(1, 2).reshape(2, 768, 32, 32), (14, 14), mode="area")
    reduced = F.layer_norm(pooled.flatten(2).transpose(1, 2), (768,)) @ projection
    return F.normalize(reduced - reduced.mean(dim=1, keepdim=True), dim=-1)


def extract():
    import torch
    from transformers import Dinov2WithRegistersModel
    from v6.data import Windows
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader
    from v204_local_foreground_alignment.extract import grids

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    original, plan = checked()
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"comparison_GPU_{job}"
    out.mkdir()
    runtime = screen.restore(out / "runtime", screen.checked())
    point = original["checkpoint"]
    stored = load(point["receipt"], runtime, read(original["checkpoint_plan"]))
    assert stored["step"] == 10000 and runtime.teacher is None
    names = {n for n, p in runtime.model.named_parameters() if p.requires_grad}
    assert names == set(stored["parameters"]) and len(names) == 336
    del stored
    assert selected_hash(runtime.model, names) == point["fingerprint"]
    runtime.model.eval().requires_grad_(False)
    assert selected_hash(runtime.model, names) == point["fingerprint"]
    native_versions = {n: p._version for n, p in runtime.model.named_parameters()}
    teacher, info = Dinov2WithRegistersModel.from_pretrained(str(DINO), local_files_only=True, output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
    teacher.eval().requires_grad_(False).cuda()
    teacher_versions = {n: p._version for n, p in teacher.named_parameters()}
    projection = {k: torch.randn(d, 64, generator=torch.Generator().manual_seed(24601)).cuda() / 8
                  for k, d in (("native", 2048), ("dinov2", 768))}
    files, comparisons = {}, {}
    for split in measure.SPLITS:
        data = Windows(split)
        features = {k: [] for k in SOURCES}
        states = []
        with torch.no_grad():
            for i, row in enumerate(original["rows"][split]):
                w = row["window"]
                item = data.at(w)
                assert w["split"] == item["split"] == split
                current = item["current"]
                seed = 246000 + 2000 * w["episode_index"] + w["frame"]
                hidden, meta = runtime.action_conditioning_pass(current, seed)
                assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external", "wrist"]
                memory = runtime.memories(hidden, current)[0]
                if i == 0:
                    assert_reader(runtime, item, seed, memory)
                features["native"].append(grids(memory, projection["native"]).cpu().numpy().astype(np.float16))
                features["dinov2"].append(teacher_grid(teacher, current, projection["dinov2"]).cpu().numpy().astype(np.float16))
                states.append(np.r_[np.eye(10)[w["task_index"]], current.proprio, w["frame"] / 520])
                if (i + 1) % 50 == 0:
                    print("MATCHED_CLEAN_FEATURES", split, i + 1, flush=True)
        path = out / f"{split}.npz"
        np.savez_compressed(path, states=states, **features)
        files[str(path)] = sha(path)
        with np.load(PREVIOUS / f"{split}.npz", allow_pickle=False) as old:
            differences = np.abs(np.array(features["native"], dtype=np.float32) - old["features"])
            assert np.array_equal(states, old["states"]) and np.isfinite(differences).all()
            comparisons[split] = dict(native_rows=len(states), exact=bool((differences == 0).all()),
                                      max_abs=float(differences.max()), mean_abs=float(differences.mean()))
    assert {n: p._version for n, p in runtime.model.named_parameters()} == native_versions
    assert {n: p._version for n, p in teacher.named_parameters()} == teacher_versions
    assert selected_hash(runtime.model, names) == point["fingerprint"]
    write(out / "completed.json", dict(utc=now(), job=job, node=node["NodeList"], plan=plan["identity_sha256"],
          sources=files, original_attempt_feature_comparison=comparisons, frozen_native_checkpoint_verified=True,
          frozen_dino_verified=True, new_policy_updates=0, new_rollouts=0, shared_bytes_written=0))


def audit(gpu):
    original, plan = checked()
    slurm_done(gpu)
    path = BASE / f"comparison_GPU_{gpu}/completed.json"
    receipt = read(path)
    assert receipt["plan"] == plan["identity_sha256"] and receipt["frozen_native_checkpoint_verified"]
    assert receipt["frozen_dino_verified"] and receipt["new_policy_updates"] == receipt["new_rollouts"] == 0
    archive = {k: {} for k in SOURCES}
    for split in measure.SPLITS:
        file = path.with_name(f"{split}.npz")
        assert sha(file) == receipt["sources"][str(file)]
        with np.load(file, allow_pickle=False) as data:
            for model in SOURCES:
                features = data[model]
                assert features.shape == (len(original["rows"][split]), 2, 196, 64) and np.isfinite(features).all()
                archive[model][split] = {"states": data["states"], "features": features}
    train, val = (original["rows"][s] for s in measure.SPLITS)
    scores = {model: {view: measure.fit_view(view, train, val, archive[model]) for view in measure.CAMERAS}
              for model in SOURCES}
    for view in measure.CAMERAS:
        for scope in ("localization_px", "near_16_to_31_px", "earlier_56_to_80_px", "real_other_object_rank"):
            assert scores["native"][view][scope]["mean"]["proprio_task"] == scores["dinov2"][view][scope]["mean"]["proprio_task"]
    out = BASE / "verified_comparison.json"
    assert not out.exists()
    write(out, dict(utc=now(), status="completed", plan=plan["identity_sha256"], original_clean_only=True,
                    results=scores, original_attempt_feature_comparison=receipt["original_attempt_feature_comparison"],
                    source_sha256=sha(path), new_policy_updates=0, new_rollouts=0))
    print(scores, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "extract", "audit"))
    cli.add_argument("gpu", nargs="?")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "extract":
        extract()
    else:
        audit(args.gpu)
