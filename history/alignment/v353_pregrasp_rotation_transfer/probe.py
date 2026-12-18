"""Measure spatial-checkpoint action sensitivity in the fixed pregrasp replay."""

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
from v331_current_spatial_edges import train
from v333_dinov3_spatial_edges import experiment as dinov3
from v337_spatial_pregrasp_transfer import probe as replay
from v352_initial_action_visual_sensitivity.readback import differences


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARMS = ("common_10k", "matched_native", "spatial_v2", "spatial_v3")
METRICS = ("translation_rms", "rotation_rms", "gripper_fraction_changed")


def freeze():
    common = train.checked()
    original = replay.checked()
    frozen = replay.BASE / "verified.json"
    report = read(frozen)
    assert report["plan"] == original["identity_sha256"] and report["old_dev_only"]
    assert report["train_updates"] == report["new_rollouts"] == 0
    assert len(report["rows"]) == 80 and all(sha(f) == h for f, h in report["sources"].items())
    start = dict(point=common["checkpoint"], training_plan=common["anchor_plan"])
    control = dict(point=common["control"], training_plan=str(train.baseline.control.PLAN))
    arms = dict(zip(ARMS[:2], (start, control), strict=True))
    inputs = [Path(__file__), BASE / "GPU.sbatch", BASE / "CPU.sbatch", replay.PLAN, Path(replay.__file__),
              frozen, replay.slots.parent.OLD_ACTIONS, train.PLAN]
    for name, branch, path in ((ARMS[2], train.BASE, train.PLAN), (ARMS[3], dinov3.BASE, dinov3.PLAN)):
        artifact = branch / "verified.json"
        proof = read(artifact)
        slurm_done(proof["training_job"])
        assert proof["complete_restore"] and proof["actual_updates"] == 5000 and proof["only_original_clean"]
        assert proof["matched_point"] == common["control"]
        arms[name] = dict(point=proof["point"], training_plan=str(path))
        inputs.append(artifact)
    for entry in arms.values():
        info = entry["point"]
        assert info["full_restore_exact"] and sha(info["receipt"]["path"]) == info["receipt"]["sha256"]
        inputs.append(Path(entry["training_plan"]))
    data = dict(utc=now(), source_replay=original["source_replay"], arms=arms,
                old_background_development_only=True, training_updates=0, new_closed_loop_rollouts=0,
                action_metrics=METRICS, effects_paired_by_task=True,
                sources={str(f): sha(f) for f in inputs})
    data["identity_sha256"] = digest(data)
    assert not PLAN.exists()
    write(PLAN, data)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in p["sources"].items())
    assert p["source_replay"] == replay.slots.checked()["identity_sha256"]
    return p


def render(part, suite, path):
    with patch.object(replay, "BASE", BASE):
        replay.render(part, suite, path)


def run(part):
    import torch
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from wrappers.models import CurrentObservation

    allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    source = replay.slots.checked()
    _, _, starts, archive = replay.slots.replay.inputs(source["snapshot"])
    original = read(replay.slots.parent.OLD_ACTIONS)["rows"]
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rows = {}
    with TemporaryDirectory(dir="/tmp", prefix="pregrasp_actions_") as tmp:
        for suite in ("clean", "plus"):
            subprocess.run([sys.executable, "-B", "-u", "-m", __spec__.name, "render", part, suite, tmp], check=True)
        receipts = {str(f): sha(f) for suite in ("clean", "plus") for f in (out / suite).glob("*.json")
                    if f.stem in source["archive_render"]}
        assert len(receipts) == 30
        assert all(source["sources"][source["archive_render"][Path(f).stem]] == h for f, h in receipts.items())
        observations = {}
        for case in source["parts"][part]:
            anchor = source["pairs"][case]
            instruction = starts["cases"][case]["actual"]["instruction"]
            assert instruction == starts["cases"][anchor]["actual"]["instruction"]
            with (np.load(Path(tmp) / f"{anchor}.npz", allow_pickle=False) as a,
                  np.load(Path(tmp) / f"{case}.npz", allow_pickle=False) as b):
                for lead in source["leads"]:
                    key = f"{case}:{lead}"
                    record = original[key]
                    replay.slots.regional.check_pair((a, b), out, anchor, case, lead, record, source, archive)
                    observations[key] = tuple(CurrentObservation(*(z[f"{lead}_{k}"].copy() for k in ("image", "wrist", "pose")),
                                                                 instruction) for z in (a, b))
                    rows[key] = dict(case=case, anchor=anchor, lead=lead, task=record["task"],
                                     seed=record["seed"], arms={})
        runtime = screen.restore(out / "runtime", screen.checked())
        for arm in ARMS:
            spec = p["arms"][arm]
            point = spec["point"]
            assert load(point["receipt"], runtime, read(spec["training_plan"]))["step"] == point["step"]
            assert fingerprint(runtime.model) == point["fingerprint"] and runtime.teacher is None
            runtime.model.eval()
            anchor_cache = {}
            for key, row in rows.items():
                clean, plus = observations[key]
                seed = row["seed"]
                id_pair = (row["anchor"], row["lead"], seed)
                action = replay.slots.regional.causal.actions
                if id_pair not in anchor_cache:
                    anchor_cache[id_pair] = action(runtime, clean, seed)
                a = anchor_cache[id_pair]
                b = action(runtime, plus, seed)
                if arm == ARMS[0]:
                    np.testing.assert_array_equal(a, original[key]["blocks"]["clean"])
                    np.testing.assert_array_equal(b, original[key]["blocks"]["ood"])
                rows[key]["arms"][arm] = dict(clean=a.tolist(), plus=b.tolist())
            assert fingerprint(runtime.model) == point["fingerprint"]
            print("ACTUAL_FROZEN_PREGRASP_POLICIES", part, arm, len(rows), flush=True)
    assert len(rows) == 40
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], part=part, rows=rows,
          render_receipts=receipts, old_anchor_reproduced=True, training_updates=0, new_closed_loop_rollouts=0,
          temporary_images_deleted=not Path(tmp).exists()))


def audit(*jobs):
    p = checked()
    source = replay.slots.checked()
    all_rows, receipts = {}, {}
    for job in jobs:
        slurm_done(job)
        path = BASE / f"GPU_{job}/completed.json"
        item = read(path)
        assert item["plan"] == p["identity_sha256"] and item["old_anchor_reproduced"] and item["temporary_images_deleted"]
        assert item["training_updates"] == item["new_closed_loop_rollouts"] == 0
        expected = {f"{c}:{t}" for c in source["parts"][item["part"]] for t in source["leads"]}
        assert set(item["rows"]) == expected and not all_rows.keys() & expected
        assert all(sha(f) == h for f, h in item["render_receipts"].items())
        all_rows.update(item["rows"])
        receipts[str(path)] = sha(path)
    assert len(all_rows) == 80
    totals = {}
    for lead in source["leads"]:
        cohort = [r for r in all_rows.values() if r["lead"] == lead]
        assert len(cohort) == 40
        tasks = np.array([r["task"] for r in cohort])
        raw = {arm: np.stack([differences(np.array(r["arms"][arm]["clean"]), np.array(r["arms"][arm]["plus"]))
                              for r in cohort]) for arm in ARMS}
        scores = {arm: dict(zip(METRICS, np.mean([x[tasks==t].mean(0) for t in set(tasks)], axis=0).tolist(), strict=True))
                  for arm, x in raw.items()}
        comparison = {}
        for arm in ARMS[2:]:
            delta = raw[arm] - raw["matched_native"]
            comparison[arm] = {m: replay.teachers.task_interval(delta[:, i], tasks) for i, m in enumerate(METRICS)}
        totals[str(lead)] = dict(cases=40, equal_task_mean=scores, paired_vs_matched_native_95=comparison)
    destination = BASE / "verified.json"
    assert not destination.exists()
    write(destination, dict(utc=now(), plan=p["identity_sha256"], summary=totals, sources=receipts,
         old_background_development_only=True, new_closed_loop_rollouts=0, training_updates=0))
    print(totals, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "render", "run", "audit"))
    parser.add_argument("args", nargs="*")
    a = parser.parse_args()
    {"freeze": freeze, "render": render, "run": run, "audit": audit}[a.stage](*a.args)
