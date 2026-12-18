"""Continue both qualified region interventions to the shared 5k endpoint."""

from argparse import ArgumentParser
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import now, sha, write
from v6.data import Windows
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct.live_readback import json_lines
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import audit, evaluate, train
from v333_dinov3_spatial_edges import experiment as dinov3
from v348_target_vs_displaced import experiment as original
from v348_target_vs_displaced import schedule


BASE = Path(__file__).resolve().parent
SMOKE_AUDIT = "7234450"


@contextmanager
def branch(arm):
    sources = read(BASE / "wrapper_lock.json")
    assert all(sha(path) == h for path, h in sources.items())
    base = BASE / arm
    output = base / "development"
    plan = schedule.PLANS / f"{arm}.json"
    with (patch.multiple(train, BASE=base, PLAN=plan, teacher_model=dinov3.teacher),
          patch.multiple(evaluate, BASE=base, OUT=output, REGISTRY=output / "registry.json")):
        yield train.checked()


def checked_smoke(arm, plan):
    slurm_done(SMOKE_AUDIT)
    path = schedule.BASE / "verified_smoke.json"
    result = read(path)
    assert result["compared_auxiliary_same_frames"] and result["original_clean_only"]
    assert all(sha(p) == h for p, h in result["sources"].items())
    raw = result["arms"][arm]
    assert raw["actual_updates"] == 16 and raw["auxiliary_updates"] == 4
    smoke = schedule.BASE / f"GPU_{raw['job']}_smoke"
    assert read(smoke / "completed.json")["plan"] == plan["identity_sha256"]
    return smoke, raw


def run(arm):
    with branch(arm) as p:
        smoke, prior = checked_smoke(arm, p)
        link = train.BASE / smoke.name
        if not link.exists():
            link.symlink_to(smoke)
        assert link.resolve() == smoke
        with np.load(schedule.COVERAGE, allow_pickle=False) as recorded:
            masks = recorded["coverage"]
        update = partial(
            original.update, aux_data=Windows("train"), arm_index=schedule.ARMS.index(arm),
            auxiliary_stream={row["index"]: row for row in p["auxiliary_stream"]}, masks=masks)
        with patch.object(train, "step", update):
            train.run("full", prior["job"])


def verify(arm, job):
    slurm_done(job)
    with branch(arm) as p:
        smoke, prior = checked_smoke(arm, p)
        log = train.BASE / f"GPU_{job}_full"
        completed = log / "completed.json"
        r = read(completed)
        assert r["plan"] == p["identity_sha256"] and r["actual_updates"] == 5000 and r["restore_exact"]
        assert r["no_teacher_in_policy"] and r["only_original_clean"] and r["shared_writes"] == 0
        assert r["coverage"]["unique_episodes"] == 308 and r["coverage"]["split"] == "train"
        point = r["point"]
        assert point["step"] == 15000 and sha(point["receipt"]["path"]) == point["receipt"]["sha256"]
        trace = log / "updates.jsonl"
        rows = json_lines(trace)
        assert len(rows) == 5000 and sha(trace) == r["trace_sha256"]
        assert rows[:16] == json_lines(smoke / "updates.jsonl")
        auxiliary = {row["index"] + 1: row for row in p["auxiliary_stream"]}
        projected = 0
        for r, spec in zip(rows, p["schedule"], strict=True):
            assert (r["step"], r["key"]) == (spec["index"] + 1, spec["key"])
            region = r["region"]
            extra = auxiliary.get(r["step"])
            assert (region is not None) == (extra is not None)
            if extra is not None:
                window = extra["window"]
                assert region["index"] == extra["mask"] and region["auxiliary_key"] == f"episode{window['episode_index']}:frame{window['frame']}"
                assert region["after"] >= -region["tolerance"] and region["applied"] <= .25 * region["ordinary"] + 1e-8
                projected += int(region["coefficient"] > 0)
        initial, final, matched = [log / name for name in ("initial.json", "validation_15000.json", "matched_validation_15000.json")]
        metrics = audit.compare(read(final), read(matched))
        files = (completed, trace, initial, final, matched, schedule.BASE / "verified_smoke.json",
                 BASE / "wrapper_lock.json")
        destination = train.BASE / "verified.json"
        assert not destination.exists()
        write(destination, dict(utc=now(), plan=p["identity_sha256"], actual_updates=5000, updated_clean_episodes=308,
               isolated_clean_validation_episodes=71, auxiliary_windows=len(auxiliary),
               auxiliary_episodes=p["auxiliary_unique_episodes"], projected_updates=projected, complete_restore=True,
               only_original_clean=True, no_teacher_in_policy=True, training_job=job, smoke_job=prior["job"],
               point=point, matched_point=p["control"], no_new_rollouts=True, metrics_vs_matched=metrics,
               sources={str(f): sha(f) for f in files}))
        print("VERIFIED_REGIONAL_ENDPOINT", arm, metrics, flush=True)


def dispatch(arm, job):
    with branch(arm):
        shared = evaluate.shared
        native_submit = shared.submit

        def submit_score(args):
            assert Path(args[-3]) == train.BASE / "GPU.sbatch" and args[-2] == evaluate.ARM
            return native_submit([*args[:-3], str(train.BASE / "DEVELOPMENT_GPU.sbatch"), arm, *args[-2:]])

        with patch.object(shared, "submit", submit_score):
            evaluate.dispatch(job)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify", "dispatch", "score"))
    parser.add_argument("arm", choices=schedule.ARMS)
    parser.add_argument("args", nargs="*")
    arguments = parser.parse_args()
    if arguments.stage == "score":
        assert len(arguments.args) == 2 and arguments.args[0] == evaluate.ARM
        with branch(arguments.arm):
            evaluate.score(int(arguments.args[1]))
    else:
        {"run": run, "verify": verify, "dispatch": dispatch}[arguments.stage](arguments.arm, *arguments.args)
