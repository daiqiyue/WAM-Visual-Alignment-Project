"""Run the exact sealed geometry schedules with the strict checkpoint schema adapted."""

from argparse import ArgumentParser
from collections import deque
import json
import os
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v227_clean_metric_geometry.depth import read


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
BRANCHES = ("depth", "height")
ORIGINAL_JOBS = {"depth": "7218410", "height": "7218795"}


def model(branch):
    if branch == "depth":
        from v229_wrist_depth_policy import prepare
    else:
        from v232_wrist_height_policy import prepare
    return prepare


def adapter(plan, recovery_sources):
    assert "sources" not in plan
    fields = plan["source_sha256"]
    assert all(fields.get(key, value) == value for key, value in recovery_sources.items())
    return dict(plan, sources={**fields, **recovery_sources})


def checked(branch):
    repair = read(PLAN)
    assert repair["identity_sha256"] == digest({k: v for k, v in repair.items() if k != "identity_sha256"})
    assert all(sha(p) == h for p, h in repair["sources"].items())
    original = model(branch).checked()
    info = repair["branches"][branch]
    assert original["identity_sha256"] == info["original_plan"]
    return info, original, adapter(original, repair["sources"])


def launch_record(branch):
    receipt = read(BASE / f"{branch}_submission.json")
    assert receipt["plan"] == read(PLAN)["identity_sha256"]
    return receipt


def train(branch):
    from v92_checkpoint_io import checkpoint
    from v229_wrist_depth_policy import train as native

    info, original, converted = checked(branch)
    started = launch_record(branch)
    assert os.environ["SLURM_JOB_ID"] == started["training_job"]
    module = model(branch)
    parent = module.OUT / f"GPU_{info['original_job']}"
    with (parent / "updates.jsonl").open() as stream:
        from itertools import islice

        previous = deque(json.loads(line) for line in islice(stream, info["replay_updates"]))
    assert len(previous) == info["replay_updates"]
    select = {int(u) for u in info["exact_validation"]}
    old_step = native.step
    old_validate = native.validate
    old_read = native.read

    def select_plan(plan):
        if plan["identity_sha256"] == original["identity_sha256"]:
            return converted
        return plan

    def read_training(path):
        return started if path == module.OUT / "submission.json" else old_read(path)

    def step(*args, **kwargs):
        row = old_step(*args, **kwargs)
        if previous:
            observed = previous.popleft()
            normalized = dict(observed)
            if branch == "height":
                normalized["depth"] = normalized.pop("height_loss_metres")
                normalized["weighted_depth_gradient"] = normalized.pop("weighted_height_gradient")
            assert row == normalized, (row, observed)
            if not previous:
                print("ORIGINAL_PREFIX_EXACT", info["replay_updates"], flush=True)
        return row

    def validate(runtime, plan, out, point, *args):
        path = old_validate(runtime, plan, out, point, *args)
        if point in select:
            counterpart = parent / path.name
            assert read(path) == read(counterpart), point
            print("ORIGINAL_VALIDATION_EXACT", point, flush=True)
        return path

    def save(path, runtime, opt, number, coverage, plan):
        assert not previous
        return checkpoint.save(path, runtime, opt, number, coverage, select_plan(plan))

    def load(receipt, runtime, plan, opt=None):
        return checkpoint.load(receipt, runtime, select_plan(plan), opt)

    with patch.multiple(native, step=step, validate=validate, read=read_training, save=save, load=load):
        if branch == "depth":
            native.run()
        else:
            from v232_wrist_height_policy import train as height

            with patch.object(height, "ORDINARY_STEP", step):
                height.run()


def evaluate(branch, shard):
    from v232_direct_recovery import entry as direct
    from v133_new_visual_motion import development as runner

    _, _, converted = checked(branch)
    started = launch_record(branch)
    original_read, original_score = runner.read, runner.score
    source = model(branch).OUT / "submission.json"

    def read_training(path):
        return started if path == source else original_read(path)

    def score(index):
        with patch.object(runner, "fit_plan", lambda: converted):
            original_score(index)

    def enqueue(mode, args):
        assert mode == branch and Path(args[-2]) == direct.BASE / "DEVELOPMENT_GPU.sbatch"
        return direct.SUBMIT([*args[:-2], str(BASE / "DEVELOPMENT_GPU.sbatch"), args[-1], branch])

    with patch.multiple(runner, read=read_training, score=score), patch.object(direct, "tagged_submit", enqueue):
        direct.execute(branch, shard)


def freeze():
    from v235_geometry_checkpoint_recovery.preflight import exercise

    assert not PLAN.exists() and not os.environ.get("CUDA_VISIBLE_DEVICES")
    sources = {str(BASE / name): sha(BASE / name) for name in (
        "entry.py", "preflight.py", "TRAIN_GPU.sbatch", "DEVELOPMENT_CPU.sbatch", "DEVELOPMENT_GPU.sbatch")}
    data = {}
    for branch in BRANCHES:
        module = model(branch)
        original = module.checked()
        job = ORIGINAL_JOBS[branch]
        assert read(module.OUT / "submission.json")["training_job"] == job
        exercise(original, adapter(original, sources))
        parent = module.OUT / f"GPU_{job}"
        prefix = 2500 if branch == "depth" else 750
        points = [10000, 10750, 12500] if branch == "depth" else [10000, 10750]
        assert all((parent / f"validation_{number}.json").is_file() for number in points)
        data[branch] = dict(original_job=job, original_plan=original["identity_sha256"],
                            replay_updates=prefix, exact_validation=points)
    p = dict(utc=now(), original_clean_only=True, original_training_budget=5000, endpoint=15000,
             branches=data, sources=sources, new_experiment=False)
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print("GEOMETRY_CHECKPOINT_PREFLIGHT", p["identity_sha256"], flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "train", "evaluate"))
    cli.add_argument("branch", choices=BRANCHES, nargs="?")
    cli.add_argument("--shard", type=int, choices=range(7))
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        assert args.branch is not None
        train(args.branch) if args.stage == "train" else evaluate(args.branch, args.shard)
