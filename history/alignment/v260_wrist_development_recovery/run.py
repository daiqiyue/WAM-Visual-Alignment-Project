"""Recover the fixed v248 evaluation with a name the native scorer accepts."""

from argparse import ArgumentParser
from pathlib import Path
import re
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v227_clean_metric_geometry.depth import read
from v248_wrist_target_residual import production
from v256_completed_geometry_capacity import resume


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
OLD = BASE / "failed_7223602"
OUT = production.BASE / "development"
ARM = "dino_wrist_target_residual"


def freeze():
    assert not PLAN.exists() and all(observe(j) == ("FAILED", "1:0") for j in ("7223088", "7223602"))
    assert not re.fullmatch("[a-z_]+", production.ARM) and re.fullmatch("[a-z_]+", ARM)
    assert "SCORED" not in (OLD / "rollout-7223602.log").read_text()
    assert not list(OUT.glob("verified_shard*.json")) and not (OUT / "candidate_summary.json").exists()
    old = read(OLD / "plan.json")
    terminal = read(production.OUT / "GPU_7221851/completed.json")
    assert old["point"]["receipt"]["sha256"] == terminal["point"]["receipt"]["sha256"]
    assert old["cases"] and len(old["cases"]) == 140 and terminal["point"]["full_restore_exact"]
    signed = (Path(__file__), BASE / "DISPATCH_CPU.sbatch", BASE / "ROLLOUT_GPU.sbatch", resume.PLAN,
              OLD / "plan.json", OLD / "dispatch.json", OLD / "team_capacity.json", OLD / "rollout-7223602.log")
    p = dict(utc=now(), checkpoint=terminal["point"]["receipt"]["sha256"], cases=old["cases"],
             protocol=old["protocol"], old_label=production.ARM, evaluator_label=ARM,
             change="rename an internal evaluator identifier; preserve checkpoint, input and rollout protocol",
             sources={str(f): sha(f) for f in signed})
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], flush=True)


def submit(branch, args):
    assert branch == "target" and Path(args[-2]) == production.BASE / "DEVELOPMENT_GPU.sbatch"
    assert args[-1] in set(map(str, range(7)))
    return resume.orientation.SUBMIT([*args[:-2], str(BASE / "ROLLOUT_GPU.sbatch"), args[-1]])


def run(shard):
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in p["sources"].items())
    if shard is not None:
        fixed = read(OUT / "plan.json")
        assert fixed["point"]["receipt"]["sha256"] == p["checkpoint"]
        assert fixed["cases"] == p["cases"] and fixed["protocol"] == p["protocol"]
    with patch.object(production, "ARM", ARM), patch.object(resume, "submit", submit):
        resume.run("target", shard)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--freeze", action="store_true")
    cli.add_argument("--shard", type=int, choices=range(7))
    a = cli.parse_args()
    freeze() if a.freeze else run(a.shard)
