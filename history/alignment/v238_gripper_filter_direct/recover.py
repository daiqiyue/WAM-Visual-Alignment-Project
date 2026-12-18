"""Continue fixed evaluation after an RGB reset failure that executed zero actions."""

import fcntl
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v121_adapter_interpolation import evaluation as reference
from v133_new_visual_motion import development as core
from . import evaluate
from .verify_prefix import run as verify_prefix


BASE = evaluate.BASE
OUT = evaluate.OUT
PRIMARY = "compute-node"
BACKUP = "compute-node"
BACKUP_PROOF = "7195746"
MAX_FAILED_RESETS = 3


def records(job, shard):
    path = core.location(shard, job)
    report = path / "status.json"
    reset = path / "reset" / "progress.json"
    worker, guard = (evaluate.read(f) for f in (report, reset))
    assert worker["job"] == job and worker["status"] == "infrastructure_error" and worker["phase"] == "reset"
    assert worker["results"] == [] and worker["no_outcome_imputed"] and guard["policy_actions"] == 0
    compared = guard["rows"][-1]["fields_exact"]
    assert not guard["rows"][-1]["passed"]
    assert compared["proprio_sha256"] and compared["instruction"] and compared["post_warmup_simulator_state_sha256"]
    assert not (compared["image_sha256"] and compared["wrist_sha256"])
    return dict(job=job,node=worker["node"],shard=shard,reason="exact RGB reset; zero policy actions",
                report_sha256=sha(report),reset_sha256=sha(reset))


def dispatch():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    launch = evaluate.read(BASE / "recovery_submission.json")
    assert launch["job"] == os.environ["SLURM_JOB_ID"]
    assert all(sha(p) == h for p,h in launch["sources"].items())
    proof = subprocess.check_output(["sacct","-X","-n","-j",BACKUP_PROOF,"-P","-o","JobIDRaw,State,ExitCode,NodeList"],text=True).strip()
    assert proof == f"{BACKUP_PROOF}|COMPLETED|0:0|{BACKUP}"
    plan, protocol = core.checked()
    assert plan["identity_sha256"] == launch["locked_eval_plan"]
    registry = OUT / "dispatch.json"
    history = OUT / "dispatch_history"
    history.mkdir(exist_ok=True)
    with (OUT/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state = evaluate.read(registry)
        archive = history / f"prior_{launch['old_controller']}.json"
        if not archive.exists():
            archive.write_bytes(registry.read_bytes())
        retries = state.setdefault("zero_action_renderer_retries", {})
        assigned = state.setdefault("assigned_renderer_nodes", {})

        def commit(label):
            state.update(utc=now(),status=label,cpu_job=launch["job"])
            write(registry,state)

        preferred = BACKUP
        for shard in range(7):
            proof = core.proof(shard)
            if proof.is_file():
                assert evaluate.read(proof)["job"] == state["jobs"][str(shard)]
                continue
            i = str(shard)
            while not proof.exists():
                job = state["jobs"].get(i)
                if job:
                    status = observe(job)
                    if status == ("COMPLETED","0:0"):
                        core.audit(shard,job,plan,protocol)
                        commit("independently_verified_shard")
                        verify_prefix()
                        break
                    if status[0] not in reference.LIVE:
                        failures = retries.setdefault(i, [])
                        assert len(failures) < MAX_FAILED_RESETS and status == ("FAILED","1:0"), status
                        evidence = records(job,shard)
                        failures.append(evidence)
                        preferred = BACKUP if evidence["node"] == PRIMARY else PRIMARY
                        del state["jobs"][i]
                        state.pop("eval_terminal",None)
                        commit("retired_verified_zero_action_allocation")
                else:
                    args = ["--time-min=00:35:00","--nodelist="+preferred,str(BASE/"DEVELOPMENT_GPU.sbatch"),i]
                    new = core.submit(args)
                    if new:
                        state["jobs"][i] = new
                        assigned[new] = preferred
                        commit("submitted_candidate_shard")
                time.sleep(30)
        core.summarize(plan)
        commit("both_fixed_endpoints_independently_verified")


if __name__ == "__main__":
    with patch.object(core,"dispatch",dispatch):
        evaluate.run(None)
