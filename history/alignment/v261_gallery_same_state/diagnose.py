"""Separate target-localization transfer from native action transfer on fixed states."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as encoder
from v250_background_pregrasp_replay import registered_score as registered, render_and_score as replay
from v251_pregrasp_action_causality import diagnose as causal
from v253_dino_wrist_action_bias.bias import offsets, wrist_bias
from v259_gallery_attention import development, probe


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
OLD_ACTIONS = causal.BASE / "GPU_7222482/completed.json"
OLD_LOCALIZATION = registered.BASE / "REGISTERED_7222321/completed.json"
ARMS = ("native", "gallery", "shifted_gallery")


def freeze():
    assert not PLAN.exists()
    clean = probe.checked()
    renderer = registered.checked()
    sequence, fixed, _, _ = replay.inputs(renderer["snapshot_job"])
    old = read(OLD_ACTIONS)
    assert old["exact_checkpoint"] == clean["source_checkpoint"]["receipt"]["sha256"]
    assert len(old["rows"]) == len(read(OLD_LOCALIZATION)["rows"]) == 80
    files = (Path(__file__), BASE / "DIAGNOSE_GPU.sbatch", BASE / "AUDIT_CPU.sbatch", probe.PLAN, registered.PLAN,
             replay.PLAN, Path(replay.__file__), OLD_ACTIONS, OLD_LOCALIZATION, development.SPLIT)
    p = dict(utc=now(), snapshot=renderer["snapshot_job"], renderer=sequence["identity_sha256"],
             checkpoint=old["exact_checkpoint"], leads=sequence["two_fixed_contact_leads"], pairs=fixed["matched_pairs"],
             arms=ARMS, clean_templates_only=True, all_state_pairs_scored=True, fit_on_plus=False,
             rgb_storage="allocated-node temporary directory only", new_policy_rollouts=0,
             primary="first-four translation RMS versus unmodified clean plan; target pixel error versus original DINO ridge readout",
             sources={str(f): sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], len(p["pairs"]), flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["clean_templates_only"] and not p["fit_on_plus"] and p["new_policy_rollouts"] == 0
    assert all(sha(f) == h for f, h in p["sources"].items())
    return p


def render(suite, tmp):
    p = checked()
    frozen = replay.inputs(p["snapshot"])
    with patch.multiple(replay, BASE=BASE, inputs=lambda _: frozen):
        replay.render(p["snapshot"], suite, tmp)


def score(p, scratch, out, fixed, starts, archive):
    import torch
    from transformers import Dinov2WithRegistersModel
    from wrappers.models import CurrentObservation
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen

    clean = probe.checked()
    point = clean["source_checkpoint"]
    rt = screen.restore(out / "runtime", screen.checked())
    assert load(point["receipt"], rt, read(clean["checkpoint_plan"]))["step"] == 10000
    assert rt.teacher is None and fingerprint(rt.model) == point["fingerprint"]
    rt.model.eval()
    teacher, info = Dinov2WithRegistersModel.from_pretrained(str(encoder.DINO), local_files_only=True, output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
    teacher.eval().requires_grad_(False).cuda()
    projection = torch.randn(768, 64, generator=torch.Generator().manual_seed(24601)).cuda() / 8
    _, states, templates, episodes = probe.training_gallery()
    task_ids = development.instruction_index()
    witnesses = read(OLD_ACTIONS)["rows"]
    location = read(OLD_LOCALIZATION)["rows"]
    results = {}
    with torch.no_grad():
        for case, parent in p["pairs"].items():
            clean_file, plus_file = out / "clean" / f"{parent}.json", out / "plus" / f"{case}.json"
            a, b = read(clean_file), read(plus_file)
            assert a["frozen_plan"] == b["frozen_plan"] == p["renderer"] and a["start_exact"] and b["start_exact"]
            assert b["baseline"] == a["baseline"] == parent and a["case"] == parent and b["case"] == case
            rec = fixed["episodes"][parent]
            assert a["command_source_sha256"] == b["command_source_sha256"] == fixed["sources"][rec["actions"]]
            ins = starts["cases"][case]["actual"]["instruction"]
            assert ins == starts["cases"][parent]["actual"]["instruction"]
            task = task_ids[development.instruction_key(ins)]
            enabled = bool(clean["gallery_episode_coverage"][str(task)])
            with (np.load(scratch / f"{parent}.npz", allow_pickle=False) as left,
                  np.load(scratch / f"{case}.npz", allow_pickle=False) as right):
                for lead, frame in zip(p["leads"], rec["frames"], strict=True):
                    key = f"{case}:{lead}"
                    prior = witnesses[key]
                    u, v = (q["frames"][str(lead)] for q in (a, b))
                    assert all(u[k] == v[k] for k in ("frame", "archive_state_hash", "exact_physics_hash", "proprio"))
                    assert u["frame"] == frame == prior["frame"] and u["exact_physics_hash"] == prior["exact_physics"]
                    assert u["archive_state_hash"] == archive["rows"][parent]["state_hashes"][str(frame)]
                    assert u["rgb"] != v["rgb"]
                    registered.check_arrays(left, lead, u)
                    registered.check_arrays(right, lead, v)
                    geo, truth = registered.geometry(left, right, u, v, lead, 1)
                    assert geo == location[key]["geometry"]["wrist_image"] and geo["mask_exact"] and geo["camera_exact"]
                    current = [CurrentObservation(*(z[f"{lead}_{s}"] for s in ("image", "wrist", "pose")), ins) for z in (left, right)]
                    native = causal.actions(rt, current[1], prior["seed"])
                    np.testing.assert_array_equal(native, np.array(prior["blocks"]["ood"]))
                    # Recompute the clean action on every matched state, not on a background-derived input.
                    clean_action = causal.actions(rt, current[0], prior["seed"])
                    np.testing.assert_array_equal(clean_action, np.array(prior["blocks"]["clean"]))
                    acts = dict.fromkeys(ARMS, native)
                    localized = None
                    if enabled:
                        scores = []
                        for sample in current:
                            tokens = encoder.teacher_grid(teacher, sample, projection)[1].cpu().numpy().astype(np.float16).astype(np.float32)
                            state = np.r_[np.eye(10)[task], sample.proprio, frame / 520]
                            prediction, _ = probe.gallery.retrieve(state, tokens, states, templates, episodes)
                            scores.append(prediction)
                        localized = registered.pairs(*scores, *truth)
                        weight = offsets(torch.as_tensor(scores[1], dtype=torch.float32, device="cuda"), clean["training_scale"])
                        shifted = weight.reshape(14, 14).roll(tuple(clean["spatial_shift"]), (0, 1)).flatten()
                        for arm, mask in (("gallery", weight), ("shifted_gallery", shifted)):
                            with wrist_bias(rt, mask) as stages:
                                acts[arm] = causal.actions(rt, current[1], prior["seed"])
                            assert len(stages) == 32
                    results[key] = dict(case=case, task=rec["task"], teacher_task=task, frame=frame, lead=lead, active=enabled,
                                        same_physics=u["exact_physics_hash"], native_exact=True,
                                        gallery=localized, ridge=location[key]["views"]["wrist_image"]["prior_dino"],
                                        clean_action=clean_action.tolist(), actions={k: v.tolist() for k, v in acts.items()})
            if len(results) % 20 == 0:
                print("MATCHED_GALLERY_PAIRS", len(results), flush=True)
    assert len(results) == 80 and fingerprint(rt.model) == point["fingerprint"]
    return results


def run():
    import torch

    allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    seq, fixed, starts, archive = replay.inputs(p["snapshot"])
    assert seq["identity_sha256"] == p["renderer"] and fixed["matched_pairs"] == p["pairs"]
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(prefix="researcher_gallery_state_", dir="/tmp") as tmp:
        for suite in ("clean", "plus"):
            subprocess.run([sys.executable, "-B", "-u", "-m", "v261_gallery_same_state.diagnose", "render", suite, tmp], check=True)
        rows = score(p, Path(tmp), out, fixed, starts, archive)
    assert not Path(tmp).exists()
    sources = {str(f): sha(f) for f in (*out.glob("clean/*.json"), *out.glob("plus/*.json"))}
    assert len(sources) == 60
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], rows=rows, sources=sources,
                                       no_persistent_images=True, training_updates=0, new_rollouts=0))


def audit(job):
    slurm_done(job)
    p = checked()
    source = BASE / f"GPU_{job}/completed.json"
    raw = read(source)
    assert raw["plan"] == p["identity_sha256"] and raw["no_persistent_images"] and raw["training_updates"] == raw["new_rollouts"] == 0
    assert all(sha(f) == h for f, h in raw["sources"].items()) and len(raw["sources"]) == 60
    assert set(raw["rows"]) == {f"{case}:{lead}" for case in p["pairs"] for lead in p["leads"]}
    refs = read(OLD_ACTIONS)["rows"]
    rows = []
    for key, row in raw["rows"].items():
        prior = refs[key]
        assert row["same_physics"] == prior["exact_physics"] and row["clean_action"] == prior["blocks"]["clean"]
        assert row["actions"]["native"] == prior["blocks"]["ood"]
        if not row["active"]:
            assert row["gallery"] is None and all(v == row["actions"]["native"] for v in row["actions"].values())
        base, command = np.array(row["clean_action"]), np.array(prior["recorded"])
        metric = {k: causal.metrics(np.array(v), base, command) for k, v in row["actions"].items()}
        rows.append({**{k: row[k] for k in ("case", "task", "lead", "active", "gallery", "ridge")}, "metrics": metric})
    scopes = {}
    for lead in p["leads"]:
        arm = [r for r in rows if r["lead"] == lead]
        loc = [r for r in arm if r["active"] and r["gallery"]["background_error_px"] is not None]
        tasks = sorted({r["task"] for r in arm})
        samples = np.random.default_rng(261).integers(0, len(tasks), (10000, len(tasks)))
        summary = {}
        for method in ARMS:
            values = [r["metrics"][method]["translation"] for r in arm]
            diffs = np.array([np.mean([r["metrics"][method]["translation"]-r["metrics"]["native"]["translation"]
                                       for r in arm if r["task"] == task]) for task in tasks])
            summary[method] = dict(median=float(np.median(values)), paired_delta_ci95=np.quantile(diffs[samples].mean(1), (.025, .975)).tolist())
        scopes[lead] = dict(cases=len(arm), active=sum(r["active"] for r in arm), localization_cases=len(loc),
                            scores_px={m: {s: float(np.mean([r[m][f"{s}_error_px"] for r in loc]))
                                          for s in ("clean", "background")} for m in ("gallery", "ridge")},
                            first_four_translation=summary,
                            jointly_improved=sum(r["gallery"]["background_error_px"] < r["ridge"]["background_error_px"] and
                                                 r["metrics"]["gallery"]["translation"] < r["metrics"]["native"]["translation"] for r in loc))
    write(BASE / "verified.json", dict(utc=now(), status="completed", plan=p["identity_sha256"], source_sha256=sha(source),
                                       scores=scopes, rows=rows, new_rollouts=0, training_updates=0))
    print(scopes, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "render", "run", "audit"))
    cli.add_argument("arg", nargs="?")
    cli.add_argument("tmp", nargs="?")
    a = cli.parse_args()
    if a.stage == "freeze":
        freeze()
    elif a.stage == "render":
        render(a.arg, a.tmp)
    elif a.stage == "run":
        run()
    else:
        audit(a.arg)
