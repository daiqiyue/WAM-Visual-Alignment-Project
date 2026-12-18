"""Test a clean exemplar score in the original wrist action readers."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v33.evaluate import array_hash
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as encoder
from v252_clean_teacher_confidence.probe import load as load_clean
from v253_dino_wrist_action_bias import probe as parent
from v253_dino_wrist_action_bias.bias import offsets, wrist_bias
from v257_clean_target_gallery import screen as gallery


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARMS = ("native", "gallery", "shifted_gallery")


def training_gallery():
    original, _ = encoder.checked()
    train = load_clean(original, "train", gallery.FEATURES["train"])
    tokens = gallery.unit(train["visual"])
    support = [r["views"]["wrist_image"]["target"]["support"] for r in train["rows"]]
    templates = gallery.unit(np.array([row[s].mean(0) for row, s in zip(tokens, support, strict=True)]))
    assert len(templates) == 321 and len(set(train["episode"])) == 148
    return tokens, train["states"], templates, train["episode"]


def task_coverage(states, episodes):
    labels = states[:, :10].argmax(1)
    return {str(task): len(set(episodes[labels == task])) for task in range(10)}


def freeze():
    assert not PLAN.exists()
    p = parent.checked()
    tokens, states, templates, episodes = training_gallery()
    coverage = task_coverage(states, episodes)
    maps = []
    for i, state in enumerate(states):
        if coverage[str(state[:10].argmax())] < 2:
            continue
        other = episodes != episodes[i]
        score, _ = gallery.retrieve(state, tokens[i], states[other], templates[other], episodes[other])
        maps.append(score - score.mean())
    scale = float(np.quantile(np.abs(np.array(maps)), .9))
    assert scale > 0
    files = (Path(__file__), BASE / "PROBE_GPU.sbatch", BASE / "AUDIT_CPU.sbatch", parent.PLAN,
             parent.BASE / "bias.py", parent.NATIVE / "initial.json", gallery.PLAN,
             gallery.BASE / "screen.py", gallery.BASE / "verified.json", gallery.FEATURES["train"])
    plan = dict(utc=now(), original_clean_only=True, arms=ARMS, training_scale=scale,
                scale_fit="90th percentile of centered clean gallery maps, no query episode in its gallery",
                gallery_episode_coverage=coverage, unsupported_task_rule="native output, no teacher forward and no extra RNG",
                source_checkpoint=p["checkpoint"], checkpoint_plan=p["checkpoint_plan"],
                validation_indices=p["validation_indices"], spatial_shift=gallery.SHIFT,
                max_pairwise_attention_odds=2, qualifying_ratio=1.03,
                gate="mean full and first-four MAE <= 103% of native, correct map lower first-four MAE than shifted, nonzero action changes",
                files={str(f): sha(f) for f in files})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print(plan["identity_sha256"], scale, flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["original_clean_only"] and all(sha(f) == h for f, h in p["files"].items())
    return p


def run():
    import torch
    from transformers import Dinov2WithRegistersModel
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen as cosmos
    from v218_proprio_memory_projection.screen import losses

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    p = checked()
    _, states, templates, episodes = training_gallery()
    assert task_coverage(states, episodes) == p["gallery_episode_coverage"]
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"GPU_{job}"
    out.mkdir()
    rt = cosmos.restore(out / "runtime", cosmos.checked())
    point = p["source_checkpoint"]
    assert load(point["receipt"], rt, read(p["checkpoint_plan"]))["step"] == 10000
    assert fingerprint(rt.model) == point["fingerprint"] and rt.teacher is None
    rt.model.eval()
    teacher, info = Dinov2WithRegistersModel.from_pretrained(str(encoder.DINO), local_files_only=True, output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
    teacher.eval().requires_grad_(False).cuda()
    projection = torch.randn(768, 64, generator=torch.Generator().manual_seed(24601)).cuda() / 8
    data = Windows("validation")
    ref = read(parent.NATIVE / "initial.json")["action_windows"]
    rows = []
    with torch.no_grad():
        for index, known in zip(p["validation_indices"], ref, strict=True):
            item = data.get(index)
            current = item["current"]
            assert item["split"] == "validation" and item["key"] == known["key"] and item["episode_index"] not in episodes
            seed = 168000 + index
            base = rt.predict_action(current, seed)
            assert tuple(losses(rt, base, item)) == (known["mae"], known["first_four"])
            if not rows:
                with wrist_bias(rt, torch.zeros(196, device="cuda")):
                    assert np.array_equal(rt.predict_action(current, seed), base)
            task = item["task_index"]
            actions = dict.fromkeys(ARMS, base)
            selected = []
            elapsed = None
            if p["gallery_episode_coverage"][str(task)]:
                state = np.r_[np.eye(10)[task], current.proprio, item["current_index"] / 520]
                torch.cuda.synchronize()
                tick = perf_counter()
                tokens = encoder.teacher_grid(teacher, current, projection)[1].cpu().numpy().astype(np.float16).astype(np.float32)
                score, selected = gallery.retrieve(state, tokens, states, templates, episodes)
                mask = offsets(torch.as_tensor(score, device="cuda", dtype=torch.float32), p["training_scale"])
                torch.cuda.synchronize()
                elapsed = perf_counter() - tick
                shifted = mask.reshape(14, 14).roll(tuple(p["spatial_shift"]), (0, 1)).flatten()
                for arm, use in (("gallery", mask), ("shifted_gallery", shifted)):
                    with wrist_bias(rt, use) as hook:
                        actions[arm] = rt.predict_action(current, seed)
                    assert len(hook) == 32 and np.isfinite(actions[arm]).all()
            scores = {}
            for arm, action in actions.items():
                mae, first = losses(rt, action, item)
                scores[arm] = dict(mae=mae, first_four=first, delta=float(np.abs(action-base).max()), sha256=array_hash(action))
            rows.append(dict(key=item["key"], episode=item["episode_index"], task=task, scores=scores,
                             online_teacher_seconds=elapsed, support_episodes=episodes[selected].tolist()))
            if len(rows) % 20 == 0:
                print("CLEAN_GALLERY_ACTION_WINDOWS", len(rows), flush=True)
    assert fingerprint(rt.model) == point["fingerprint"] and len(rows) == 142
    write(out / "completed.json", dict(utc=now(), gpu=job, node=node["NodeList"], plan=p["identity_sha256"],
          original_clean_only=True, policy_updates=0, new_rollouts=0, rows=rows))


def audit(job):
    slurm_done(job)
    p = checked()
    proof = BASE / f"GPU_{job}/completed.json"
    d = read(proof)
    assert d["plan"] == p["identity_sha256"] and d["original_clean_only"] and d["policy_updates"] == d["new_rollouts"] == 0
    groups = defaultdict(list)
    ref = read(parent.NATIVE / "initial.json")["action_windows"]
    metrics = ("mae", "first_four")
    for own, old in zip(d["rows"], ref, strict=True):
        assert own["key"] == old["key"] and all(own["scores"]["native"][m] == old[m] for m in metrics)
        assert own["episode"] not in own["support_episodes"] and len(set(own["support_episodes"])) == len(own["support_episodes"])
        available = p["gallery_episode_coverage"][str(own["task"])]
        assert len(own["support_episodes"]) == min(available, gallery.K)
        if available:
            assert 0 < own["online_teacher_seconds"]
        else:
            assert own["online_teacher_seconds"] is None
            assert all(own["scores"][a] == own["scores"]["native"] for a in ARMS)
        groups[own["episode"]].append(own["scores"])
    assert len(groups) == 71
    values = {arm: np.array([[np.mean([r[arm][m] for r in group]) for m in metrics] for group in groups.values()]) for arm in ARMS}
    means = {arm: dict(zip(metrics, arr.mean(0).tolist(), strict=True)) for arm, arr in values.items()}
    draws = np.random.default_rng(259).integers(0, len(groups), (10000, len(groups)))
    other = {arm: np.quantile((values["gallery"] - values[arm])[draws].mean(1), [.025, .975], axis=0).T.tolist()
             for arm in ("native", "shifted_gallery")}
    ratio = {m: means["gallery"][m] / means["native"][m] for m in metrics}
    changed = sum(r["scores"]["gallery"]["delta"] >= .001 for r in d["rows"])
    passes = all(v <= p["qualifying_ratio"] for v in ratio.values()) and means["gallery"]["first_four"] < means["shifted_gallery"]["first_four"] and changed > 0
    latency = [r["online_teacher_seconds"] for r in d["rows"] if r["online_teacher_seconds"] is not None]
    result = dict(utc=now(), status="completed", source=sha(proof), plan=p["identity_sha256"], means=means,
                  changed_ge_0_001=changed, ratios_to_native=ratio, gallery_minus_95=other,
                  clean_screen_passed=passes, median_teacher_ms=float(1000*np.median(latency)),
                  active_windows=len(latency), fallback_windows=len(d["rows"])-len(latency))
    path = BASE / "verified.json"
    assert not path.exists()
    write(path, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "audit"))
    parser.add_argument("job", nargs="?")
    a = parser.parse_args()
    if a.stage == "freeze":
        freeze()
    elif a.stage == "run":
        run()
    else:
        audit(a.job)
