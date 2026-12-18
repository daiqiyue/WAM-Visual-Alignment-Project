"""Register a clean-label, training, and direct-evaluation dependency chain."""

import fcntl
from pathlib import Path
import subprocess

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v166_clean_object_motion_readout.probe import read
from v216_contact_direct.live_readback import OUT as CONTROL
from v217_visual_proprio_reliability.static_context_population import BASE as LABELS


BASE = Path(__file__).resolve().parent
OUT = BASE/"production"
SUBMISSION = OUT/"submission.json"


def submit(script, parents):
    dependency = "afterok:" + ":".join(parents)
    result = subprocess.check_output(["sbatch","--parsable",f"--dependency={dependency}",
                                      "--kill-on-invalid-dep=yes",str(BASE/script)],text=True).strip()
    job = result.split(";")[0]
    assert job.isdigit(), result
    return job


def run():
    OUT.mkdir(exist_ok=True)
    controls = read(CONTROL/"submission.json")
    labels = read(LABELS/"audit_submission.json")
    source_status = observe(labels["job"])
    assert source_status[0] in ("PENDING","RUNNING","COMPLETING","COMPLETED"), source_status
    sources = {str(BASE/name):sha(BASE/name) for name in
               ("train.py","development.py","TRAIN_GPU.sbatch","DEVELOPMENT_GPU.sbatch","DEVELOPMENT_CPU.sbatch","PAIRED_CPU.sbatch")}
    with (OUT/"launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = read(SUBMISSION) if SUBMISSION.exists() else {}
        if previous:
            assert previous["sources"] == sources
            assert previous["label_audit"] == labels["job"] and previous["matched_evaluation"] == controls["evaluators"]["matched_native"]
        else:
            previous = dict(utc=now(), label_audit=labels["job"], matched_evaluation=controls["evaluators"]["matched_native"],
                            sources=sources, training_source="original clean LIBERO-10", fixed_steps=5000, jobs={})
        stages = (("training_job", "TRAIN_GPU.sbatch", lambda: [previous["label_audit"]]),
                  ("development_job", "DEVELOPMENT_CPU.sbatch", lambda: [previous["training_job"]]),
                  ("paired_job", "PAIRED_CPU.sbatch", lambda: [previous["development_job"], previous["matched_evaluation"]]))
        for key, script, deps in stages:
            if key not in previous:
                parents = deps()
                previous[key] = submit(script, parents)
                previous["jobs"][key] = {"job":previous[key],"afterok":parents}
                write(SUBMISSION,previous)
        print(SUBMISSION, previous["jobs"], flush=True)


if __name__ == "__main__":
    run()
