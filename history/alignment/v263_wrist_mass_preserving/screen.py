"""Validate fixed gallery scores with camera mass conserved in the original action head."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v259_gallery_attention import probe as original
from .attention import fixture, wrist_attention


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"


def freeze():
    assert not PLAN.exists()
    fixture_result = fixture()
    p = original.checked()
    jobs = (original.BASE / "submission.txt").read_text().splitlines()
    assert len(jobs) == 2
    for job in jobs:
        slurm_done(job)
    archived = original.BASE / f"GPU_{jobs[0]}/completed.json"
    verified = read(original.BASE / "verified.json")
    assert sha(archived) == verified["source"] and verified["plan"] == p["identity_sha256"]
    files = (Path(__file__), BASE / "attention.py", BASE / "SCREEN_GPU.sbatch", BASE / "AUDIT_CPU.sbatch",
             original.PLAN, original.BASE / "verified.json", archived)
    p["files"].update({str(f): sha(f) for f in files})
    p.update(utc=now(), reference_gallery=str(archived), cpu_attention_fixture=fixture_result,
             variant="preserve total native current-wrist probability separately per action query and head",
             admission="native clean error and shifted-map criteria from signed gallery protocol; report both variants on every window")
    p["identity_sha256"] = digest({k: v for k, v in p.items() if k != "identity_sha256"})
    write(PLAN, p)
    print(p["identity_sha256"], fixture_result, flush=True)


def run():
    with patch.multiple(original, BASE=BASE, PLAN=PLAN, wrist_bias=wrist_attention):
        original.run()


def audit(job):
    with patch.multiple(original, BASE=BASE, PLAN=PLAN):
        original.audit(job)
    result = read(BASE / "verified.json")
    p = read(PLAN)
    before, after = read(p["reference_gallery"]), read(BASE / f"GPU_{job}/completed.json")
    groups = defaultdict(list)
    keys = ("mae", "first_four")
    for a, b in zip(before["rows"], after["rows"], strict=True):
        assert a["key"] == b["key"] and a["episode"] == b["episode"] and a["support_episodes"] == b["support_episodes"]
        assert a["scores"]["native"] == b["scores"]["native"]
        groups[a["episode"]].append([b["scores"]["gallery"][k] - a["scores"]["gallery"][k] for k in keys])
    changes = np.array([np.mean(v, 0) for v in groups.values()])
    draws = np.random.default_rng(263).integers(0, len(groups), (10000, len(groups)))
    fields = dict(zip(keys, np.quantile(changes[draws].mean(1), (.025, .975), axis=0).T.tolist(), strict=True))
    report = dict(utc=now(), phase="clean action validation", plan=p["identity_sha256"], clean_source=result["source"],
                  first_gallery_source=sha(p["reference_gallery"]), readout_compare_ci95=fields,
                  mean_delta=dict(zip(keys, changes.mean(0).tolist(), strict=True)),
                  action_screen_passed=result["clean_screen_passed"], scored_rollouts=0)
    write(BASE / "comparison.json", report)
    print(report, flush=True)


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
