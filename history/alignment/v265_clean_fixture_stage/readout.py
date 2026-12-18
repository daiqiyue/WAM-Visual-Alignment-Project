"""Compare fixture-stage observability in the original action memory and frozen DINOv2."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import predict, ridge, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as encoder
from v259_gallery_attention import probe as source
from . import mine


BASE = Path(__file__).resolve().parent
LABELS = BASE / "verified_labels.json"
ARMS = ("clock", "proprio", "native_video", "dinov2")


def lock():
    p = mine.checked()
    labels = read(LABELS)
    assert labels["plan"] == p["identity_sha256"] and labels["original_only"] and labels["new_rgb_from_replay"] == 0
    assert all(sha(f) == h for f, h in labels["sources"].items())
    return p, labels


def run():
    import torch
    from torch.nn import functional as F
    from transformers import Dinov2WithRegistersModel
    from v6.data import Windows
    from v66_arps.state import current_camera_tokens
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, labels = lock()
    point = source.checked()["source_checkpoint"]
    prompt = source.checked()["checkpoint_plan"]
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"GPU_{job}"
    out.mkdir()
    rt = screen.restore(out / "runtime", screen.checked())
    assert load(point["receipt"], rt, read(prompt))["step"] == 10000 and fingerprint(rt.model) == point["fingerprint"]
    assert rt.teacher is None
    rt.model.eval()
    dino, info = Dinov2WithRegistersModel.from_pretrained(str(encoder.DINO), local_files_only=True, output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
    dino.eval().requires_grad_(False).cuda()
    positions = torch.randn((2048, 32), generator=torch.Generator().manual_seed(26501)).cuda()/32**.5
    projection = torch.randn((768, 64), generator=torch.Generator().manual_seed(24601)).cuda()/8
    teacher_reduction = torch.randn((64, 32), generator=torch.Generator().manual_seed(26502)).cuda()/32**.5
    datasets = {s: Windows(s) for s in ("train", "validation")}
    rows, checked_tasks = [], set()

    def reduce(field):
        assert field.shape == (2, 14, 14, 32)
        return field.reshape(2, 2, 7, 2, 7, 32).mean(dim=(2, 4)).reshape(-1).cpu().tolist()

    with torch.no_grad():
        for ep in labels["rows"]:
            if not ep["windows"]:
                continue
            api = datasets[ep["split"]]
            table, _ = api.episode(ep["episode"])
            from v128_clean_motion_prior.retrieval import pose, motion

            for frame in ep["windows"]:
                index = frame["frame"]
                w = dict(episode_index=ep["episode"], frame=index, task_index=ep["task"], split=ep["split"])
                item = api.at(w)
                current = item["current"]
                past = np.asarray(table.iloc[index-8]["observation.state"], dtype=np.float32)
                proprio = np.r_[pose(current.proprio[None])[0], motion(current.proprio[None], past[None])[0]]
                seed = 265000 + 2000*ep["episode"] + index
                feature, meta = rt.action_conditioning_pass(current, seed)
                assert meta["camera_order"] == ["external", "wrist"] and not meta["GT_future_in_condition"]
                memory = rt.memories(feature, current)[0]
                if ep["task"] not in checked_tasks:
                    assert_reader(rt, item, seed, memory)
                    checked_tasks.add(ep["task"])
                video = F.layer_norm(current_camera_tokens(memory).reshape(2, 14, 14, 2048).float(), (2048,)) @ positions
                teacher = encoder.teacher_grid(dino, current, projection) @ teacher_reduction
                rows.append(dict(window=w, proprio=proprio.tolist(), native_video=reduce(video),
                                 dinov2=reduce(teacher.reshape(2, 14, 14, 32)), pending=frame["fixture_pending"], aperture=frame["aperture"]))
            if len(rows) % 20 <= 5:
                print("FIXTURE_FEATURE_WINDOWS", len(rows), flush=True)
    assert checked_tasks == set(mine.TASKS) and fingerprint(rt.model) == point["fingerprint"]
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], physical_labels=sha(LABELS), job=job, node=node["NodeList"],
                                       rows=rows, exact_first_reader_checked=sorted(checked_tasks), raw_clean_only=True, policy_updates=0))


def features(rows, arm):
    time = np.array([r["window"]["frame"] for r in rows], dtype=np.float64)/520
    parts = [np.c_[time, time**2, time**3]]
    if arm != "clock":
        parts.append(np.array([r["proprio"] for r in rows]))
    if arm in ("native_video", "dinov2"):
        parts.append(np.array([r[arm] for r in rows]))
    return np.concatenate(parts, axis=1)


def analyze(task, extraction):
    def part(split):
        return [r for r in extraction if r["window"]["task_index"] == task and r["window"]["split"] == split]
    train, held = part("train"), part("validation")
    e_train, e_held = (np.array([r["window"]["episode_index"] for r in rows]) for rows in (train, held))
    assert not set(e_train) & set(e_held)
    if not len(e_train) or not len(e_held):
        return dict(train_episodes=len(set(e_train)), heldout_episodes=len(set(e_held)), heldout_windows=len(held), metrics=None)
    y, truth = (np.array([[r["pending"], r["aperture"]] for r in rows]) for rows in (train, held))
    groups = np.unique(e_held)
    draws = np.random.default_rng(265).integers(0, len(groups), (10000, len(groups)))
    values, scored = {}, {}
    for a in ARMS:
        fit = ridge(features(train, a), y, weight_by_episode(e_train), .7)
        pred = predict(features(held, a), fit).clip(0, 1)
        vals = np.c_[np.square(pred[:, 0]-truth[:, 0]), (pred[:, 0] >= .5) == truth[:, 0], np.abs(pred[:, 1]-truth[:, 1])]
        values[a] = np.array([vals[e_held == ep].mean(axis=0) for ep in groups])
        scored[a] = pred.tolist()
    results = {}
    for a in ARMS:
        mean = values[a].mean(0)
        delta = (values[a]-values["proprio"])[draws].mean(1)
        results[a] = dict(brier=float(mean[0]), accuracy=float(mean[1]), joint_gap_mae=float(mean[2]),
                          brier_delta_ci95=np.quantile(delta[:, 0], (.025, .975)).tolist())
    rows = [dict(window=r["window"], truth=truth[i].tolist(), predictions={k: v[i] for k, v in scored.items()}) for i, r in enumerate(held)]
    return dict(train_episodes=len(set(e_train)), heldout_episodes=len(groups), heldout_windows=len(held), metrics=results, rows=rows)


def audit(job):
    slurm_done(job)
    p, labels = lock()
    out = BASE / f"GPU_{job}/completed.json"
    proof = read(out)
    assert proof["plan"] == p["identity_sha256"] and proof["physical_labels"] == sha(LABELS) and proof["raw_clean_only"]
    assert proof["policy_updates"] == 0 and proof["exact_first_reader_checked"] == list(mine.TASKS)
    expected = [(e["episode"], r["frame"], r["fixture_pending"], r["aperture"]) for e in labels["rows"] for r in e["windows"]]
    assert expected == [(r["window"]["episode_index"], r["window"]["frame"], r["pending"], r["aperture"]) for r in proof["rows"]]
    results = {str(task): analyze(task, proof["rows"]) for task in mine.TASKS}
    write(BASE / "verified_readout.json", dict(utc=now(), status="completed", plan=p["identity_sha256"], source=sha(out), results=results,
                                               policy_updates=0, real_rollouts=0))
    print({k: v["metrics"] for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    a = ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=("run", "audit"))
    a.add_argument("job", nargs="?")
    p = a.parse_args()
    run() if p.stage == "run" else audit(p.job)
