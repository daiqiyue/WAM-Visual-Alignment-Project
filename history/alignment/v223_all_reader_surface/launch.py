"""Submit the all-reader training and downstream direct score once per plan."""

import fcntl
import json
from pathlib import Path
import subprocess

from v33.common import ROOT, now, sha, write


BASE = Path(__file__).resolve().parent
OUT = BASE/"production"
LABELS = BASE.parent/"v222_clean_surface_coverage"
MATCH = BASE.parent/"v216_contact_direct/production/submission.json"


def read(path):
    return json.loads(path.read_bytes())


def submit(script,parents):
    dependency = "afterok:" + ":".join(parents)
    output = subprocess.check_output(["sbatch","--parsable",f"--dependency={dependency}","--kill-on-invalid-dep=yes",
                                      str(BASE/script)],text=True).strip()
    job = output.split(";")[0]
    assert job.isdigit(), output
    return job


def run():
    probe = read(LABELS/"probe_submission.json")
    audit = read(LABELS/"audit_submission.json")
    assert probe["label_audit"]==audit["job"] and probe["source_training_only_original_clean"]
    assert probe["new_rollouts"]==probe["policy_updates"]==probe["shared_writes"]==0
    match = read(MATCH)
    ancestors = (BASE.parent/"v221_surface_consistency/train.py", BASE.parent/"v221_surface_consistency/development.py",
                 BASE.parent/"v221_surface_consistency/all_reader_probe.py", ROOT/"dataset_split_v3.json", MATCH,
                 LABELS/"audit_submission.json", LABELS/"probe_submission.json")
    signed = ("train.py","development.py","TRAIN_GPU.sbatch","DEVELOPMENT_CPU.sbatch","DEVELOPMENT_GPU.sbatch","PAIRED_CPU.sbatch")
    sources = {str(path):sha(path) for path in (*ancestors,*(BASE/name for name in signed))}
    OUT.mkdir(exist_ok=True)
    with (OUT/"launch.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        receipt = OUT/"submission.json"
        state = read(receipt) if receipt.exists() else dict(utc=now(),sources=sources,label_audit=audit["job"],gradient_probe=probe["job"],
                matched_evaluation=match["evaluators"]["matched_native"],original_clean_only=True,new_updates=5000,jobs={})
        assert state["sources"]==sources and state["gradient_probe"]==probe["job"] and state["label_audit"]==audit["job"]
        for key,script,dependency in (
                ("training_job","TRAIN_GPU.sbatch",lambda:[state["gradient_probe"]]),
                ("development_job","DEVELOPMENT_CPU.sbatch",lambda:[state["training_job"]]),
                ("paired_job","PAIRED_CPU.sbatch",lambda:[state["development_job"],state["matched_evaluation"]])):
            if key not in state:
                parents = dependency()
                state[key] = submit(script,parents)
                state["jobs"][key] = dict(job=state[key],afterok=parents)
                write(receipt,state)
        print(state["jobs"],flush=True)


if __name__ == "__main__":
    run()
