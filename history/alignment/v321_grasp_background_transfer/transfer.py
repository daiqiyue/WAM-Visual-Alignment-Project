"""Measure clean-fitted grasp readouts on the existing paired background states."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import sys

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v33.evaluate import array_hash
from v182_joint_object_localization.probe import predict, ridge, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v250_background_pregrasp_replay import registered_score, render_and_score, snapshots
from v314_fixture_shape_ood_transfer.transfer import design
from v319_grasp_projection_coverage.project import one
from v320_contact_lead_visual_probe import probe


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
LEAD = probe.LEAD
VIEWS = probe.labels.VIEWS
ARMS = probe.ARMS
SNAPSHOT_JOB = "7222062"
ARCHIVE_RENDER = "7222321"


def freeze():
    native = probe.checked()
    verification = probe.BASE / "verified.json"
    completed = read(verification)
    archive = registered_score.checked()
    original, fixed, _, _ = render_and_score.inputs(SNAPSHOT_JOB)
    assert archive["renderer_plan"] == original["identity_sha256"]
    assert completed["record"] == native["identity_sha256"] and completed["fit_clean_only"]
    assert len(fixed["episodes"]) == 20 and len(fixed["matched_pairs"]) == 40
    raw_tasks = {Path(v["bddl"]).stem: k for k, v in probe.labels.checked()["tasks"].items()}
    task_map = {c["task"]: raw_tasks[Path(c["bddl"]).stem] for c in fixed["episodes"].values()}
    assert len(task_map) == len(set(task_map.values())) == 10
    old_reports = {}
    for suite, cases in (("clean", fixed["episodes"]), ("plus", fixed["matched_pairs"])):
        for case in cases:
            old_reports[case] = str(render_and_score.BASE / f"GPU_{ARCHIVE_RENDER}" / suite / f"{case}.json")
    files = [Path(__file__), BASE/"CPU.sbatch", BASE/"GPU.sbatch", verification, probe.PLAN,
             snapshots.PLAN, render_and_score.PLAN, registered_score.PLAN, *map(Path, old_reports.values())]
    files += [Path(p) for p in completed["sources"]]
    plan = dict(utc=now(), original_clean_fit=True, new_policy_updates=0, new_policy_rollouts=0,
                task_map=task_map, lead=LEAD, train_features=completed["sources"],
                old_frame_reports=old_reports, pairs=fixed["matched_pairs"],
                primary="wrist projected body origin with exact camera and physical state",
                display="256 replay RGB resized to original 128 camera size by BOX",
                sources={str(p): sha(p) for p in files})
    plan["identity_sha256"] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)


def checked():
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k: v for k, v in plan.items() if k != "identity_sha256"})
    assert all(sha(p) == h for p, h in plan["sources"].items())
    return plan


def matrix(rows, arm, view):
    base = np.asarray([r["proprio_time"] for r in rows])
    return base if arm == ARMS[0] else np.c_[base, [r[arm][view] for r in rows]]


def target(rows, view):
    return np.asarray([r["sample"]["views"][view]["pixel_128"] for r in rows]) / 128


def prepare():
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    plan = checked()
    official = read(probe.BASE/"verified.json")
    output = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}"
    output.mkdir()
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT/"phase1/configs/libero")
    sys.path.insert(0, str(ROOT/"phase1/vendor/LIBERO"))
    prepare_simulator_logging(output)
    fits = {}
    for path in plan["train_features"]:
        for task, allrows in read(path)["tasks"].items():
            fits[task] = []
            for v, name in enumerate(VIEWS):
                eligible = [r for r in allrows if r["sample"]["views"][v]["in_frame"]]
                train, valid = ([r for r in eligible if r["sample"]["split"] == s] for s in ("train", "validation"))
                train_ids = np.array([r["sample"]["episode"] for r in train])
                assert set(train_ids).isdisjoint(r["sample"]["episode"] for r in valid)
                arm_fits = {}
                for arm in ARMS:
                    fit = ridge(matrix(train, arm, v), target(train, v), weight_by_episode(train_ids), .7)
                    measured = np.linalg.norm((predict(matrix(valid, arm, v), fit).clip(0, 1) - target(valid, v)) * 128, axis=-1)
                    reference = official["per_task"][task][name]["held_px"][arm]
                    np.testing.assert_allclose(measured, [reference[str(r["sample"]["episode"])] for r in valid], atol=1e-10, rtol=0)
                    arm_fits[arm] = [x.tolist() for x in fit]
                fits[task].append(arm_fits)
    _, fixed, _, stored = render_and_score.inputs(SNAPSHOT_JOB)
    state = {}
    for case, original in fixed["episodes"].items():
        frame = original["contact_step"] - LEAD
        previous = max(0, frame - 8)
        old = stored["rows"][case]
        states, poses, _ = snapshots.snapshot_row(case, dict(original, frames=sorted({*original["frames"], previous} - {0})))
        assert array_hash(states[frame]) == old["state_hashes"][str(frame)]
        assert array_hash(poses[frame]) == old["proprio_hashes"][str(frame)]
        trace = read(original["trace"])
        point = trace["samples"][frame][2][trace["subjects"].index(original["target"])]
        state[case] = dict(past=poses[previous].tolist(), frame=frame, point=point)
    write(output/"completed.json", dict(plan=plan["identity_sha256"], clean_validation_exact=True, fits=fits, state=state))
    print("CLEAN_FIT_AND_ARCHIVED_POSES", len(fits), len(state), flush=True)


def extract(suite, prepared):
    from PIL import Image
    import torch
    from torch.nn import functional as F
    from transformers import Dinov2WithRegistersModel
    from wrappers.models import CurrentObservation
    from v66_arps.state import current_camera_tokens
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader
    from v246_pregrasp_target_localization import recover_and_compare as enc
    from v315_raw_camera_probe_recovery.extract import teacher_grid
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = checked()
    original = render_and_score.inputs(SNAPSHOT_JOB)
    _, fixed, protocol, _ = original
    frozen = probe.checked()
    source = BASE/f"CPU_{prepared}/completed.json"
    fitted = read(source)
    assert fitted["plan"] == plan["identity_sha256"] and fitted["clean_validation_exact"]
    own = os.environ["SLURM_JOB_ID"]
    output = BASE/f"GPU_{own}"
    output.mkdir()
    cases = {c: c for c in fixed["episodes"]} if suite == "clean" else plan["pairs"]
    with TemporaryDirectory(dir="/tmp", prefix=f"grasp_background_{own}_") as tmp:
        with patch.object(render_and_score, "BASE", BASE), patch.object(render_and_score, "inputs", lambda _: original):
            render_and_score.render(SNAPSHOT_JOB, suite, tmp)
        rt = screen.restore(output/"runtime", screen.checked())
        point = frozen["point"]
        fingerprint = FrozenCheckpointFingerprint()
        assert load(point["receipt"], rt, read(frozen["checkpoint_plan"]))["step"] == 10000
        assert fingerprint(rt.model) == point["fingerprint"] and rt.teacher is None
        rt.model.eval().requires_grad_(False)
        dino, info = Dinov2WithRegistersModel.from_pretrained(str(enc.DINO), local_files_only=True, output_loading_info=True)
        assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
        dino = dino.eval().requires_grad_(False).cuda()
        npj = torch.randn((2048,32), generator=torch.Generator().manual_seed(26501)).cuda()/32**.5
        dp = torch.randn((768,64), generator=torch.Generator().manual_seed(24601)).cuda()/8
        dq = torch.randn((64,32), generator=torch.Generator().manual_seed(26502)).cuda()/32**.5

        def pool(features):
            return F.adaptive_avg_pool2d(features.reshape(2,14,14,32).permute(0,3,1,2), (4,4)).reshape(2,-1).cpu().tolist()

        rows = {}
        with torch.no_grad():
            for index, (case, clean) in enumerate(cases.items()):
                report = read(output/suite/f"{case}.json")
                assert report == read(plan["old_frame_reports"][case]) and report["start_exact"]
                past = fitted["state"][clean]
                frame = past["frame"]
                seed = 321000 + 2000 * fixed["episodes"][clean]["task"] + frame
                with np.load(Path(tmp)/f"{case}.npz", allow_pickle=False) as data:
                    stamp = report["frames"][str(LEAD)]
                    registered_score.check_arrays(data, LEAD, stamp)
                    assert stamp["frame"] == frame
                    rgb = [np.array(Image.fromarray(data[f"{LEAD}_{v}"]).resize((128,128), Image.Resampling.BOX))
                           for v in ("image", "wrist")]
                    robot = data[f"{LEAD}_pose"]
                    cameras = data[f"{LEAD}_cameras"]
                o = CurrentObservation(*rgb, robot, protocol["cases"][case]["actual"]["instruction"])
                h, meta = rt.action_conditioning_pass(o, seed)
                assert meta["camera_order"] == ["external", "wrist"] and not meta["GT_future_in_condition"]
                memory = rt.memories(h, o)[0]
                if index == 0:
                    assert_reader(rt, {"current": o}, seed, memory)
                task = plan["task_map"][str(fixed["episodes"][clean]["task"])]
                prior_pose = np.asarray(past["past"], dtype=np.float32)
                feature = dict(proprio_time=design(robot[None], prior_pose[None], [frame])[0],
                               memory=pool(F.layer_norm(current_camera_tokens(memory).float(), (2048,)) @ npj),
                               dino=pool(teacher_grid(dino, o, dp) @ dq))
                views = {}
                for v, (name, cam) in enumerate(zip(VIEWS, cameras, strict=True)):
                    center = one(past["point"], dict(name=name, position=cam[:3], rotation=cam[3:12].reshape(3,3), fovy=cam[12]))
                    predictions = {a: (predict(matrix([feature], a, v), tuple(map(np.asarray, f)))[0].clip(0,1)*128).tolist()
                                   for a, f in fitted["fits"][task][v].items()}
                    views[name] = dict(center=center, predictions=predictions, camera=array_hash(cam), mask_pixels=stamp["mask_pixels"][v])
                rows[case] = dict(clean=clean, seed=seed, stamp=stamp, views=views)
        assert fingerprint(rt.model) == point["fingerprint"] and len(fingerprint.parameters) == 336
    write(output/"completed.json", dict(plan=plan["identity_sha256"], suite=suite, fit_sha256=sha(source), rows=rows,
                                       policy_updates=0, policy_rollouts=0, temporary_rgb_cleaned=True))


def audit(clean_job, plus_job):
    from v166_clean_object_motion_readout.probe import slurm_done

    plan = checked()
    for j in (clean_job, plus_job):
        slurm_done(j)
    clean, plus = (read(BASE/f"GPU_{j}/completed.json") for j in (clean_job, plus_job))
    assert clean["fit_sha256"] == plus["fit_sha256"]
    assert set(plus["rows"]) == set(plan["pairs"]) and set(clean["rows"]) == set(plan["pairs"].values())
    assert all(r["plan"] == plan["identity_sha256"] and r["temporary_rgb_cleaned"] and
               r["policy_updates"] == r["policy_rollouts"] == 0 for r in (clean, plus))
    scores = {}
    for case, parent in plan["pairs"].items():
        a, b = clean["rows"][parent], plus["rows"][case]
        assert a["seed"] == b["seed"] and a["stamp"]["rgb"] != b["stamp"]["rgb"]
        assert all(a["stamp"][k] == b["stamp"][k] for k in ("frame", "exact_physics_hash", "proprio"))
        row = {}
        for name in VIEWS:
            x, y = a["views"][name], b["views"][name]
            if name == "robot0_eye_in_hand":
                assert x["camera"] == y["camera"] and x["center"] == y["center"]
            np.testing.assert_allclose(x["predictions"][ARMS[0]], y["predictions"][ARMS[0]], rtol=0, atol=1e-12)
            if x["center"]["in_frame"] and y["center"]["in_frame"]:
                def errors(q):
                    return {arm: float(np.linalg.norm(np.subtract(p, q["center"]["pixel_128"])))
                            for arm, p in q["predictions"].items()}
                row[name] = dict(clean=errors(x), background=errors(y))
        scores[case] = dict(clean_case=parent, scores=row)
    path = BASE / "verified.json"
    assert not path.exists()
    write(path, dict(utc=now(), plan=plan["identity_sha256"], pairs=len(scores), rows=scores,
                     clean_only_fit=True, new_rollouts=0, new_policy_updates=0))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "prepare", "extract", "audit"))
    cli.add_argument("args", nargs="*")
    args = cli.parse_args()
    {"freeze": freeze, "prepare": prepare, "extract": extract, "audit": audit}[args.stage](*args.args)
