"""Resume a locked geometry evaluation after a verified zero-action RGB failure."""

from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v121_adapter_interpolation import evaluation as reference
from v133_new_visual_motion import development as runner
from v235_geometry_checkpoint_recovery import entry
from v238_gripper_filter_direct import recover as vetted


BASE = Path(__file__).resolve().parent
RENDERER_ATTESTATION = "7220213"


def dispatch(branch):
    from v227_clean_metric_geometry.depth import read

    launch = read(BASE / f"renderer_resume_{branch}.json")
    assert os.environ["SLURM_JOB_ID"] == launch["job"] and launch["branch"] == branch
    assert all(sha(path) == checksum for path,checksum in launch["sources"].items())
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    accepted_node = subprocess.check_output(
        ["sacct","-X","-n","-j",RENDERER_ATTESTATION,"-P","-o","JobIDRaw,State,ExitCode,NodeList"],
        text=True,
    ).strip()
    assert accepted_node == f"{RENDERER_ATTESTATION}|COMPLETED|0:0|{vetted.BACKUP}"
    plan, protocol = runner.checked()
    assert plan["identity_sha256"] == launch["eval_plan"]
    registry = runner.OUT/"dispatch.json"
    history = runner.OUT/"dispatch_history"
    history.mkdir(exist_ok=True)
    with (runner.OUT/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state = read(registry)
        archive = history/f"prior_{launch['old_controller']}.json"
        if not archive.exists():
            archive.write_bytes(registry.read_bytes())
        retries = state.setdefault("zero_action_renderer_retries", {})
        assigned = state.setdefault("assigned_renderer_nodes", {})
        preferred = vetted.BACKUP

        def commit(status):
            state.update(utc=now(),status=status,cpu_job=launch["job"])
            write(registry,state)

        for shard in range(7):
            key = str(shard)
            proof = runner.proof(shard)
            if proof.exists():
                assert read(proof)["job"] == state["jobs"][key]
                assert read(proof)["eval_plan_sha256"] == plan["identity_sha256"]
                continue
            while not proof.exists():
                job = state["jobs"].get(key)
                if job:
                    status = observe(job)
                    if status == ("COMPLETED","0:0"):
                        runner.audit(shard,job,plan,protocol)
                        commit("independently_verified_shard")
                        break
                    if status[0] not in reference.LIVE:
                        failures = retries.setdefault(key,[])
                        assert status == ("FAILED","1:0") and len(failures) < vetted.MAX_FAILED_RESETS, status
                        evidence = vetted.records(job,shard)
                        report = read(runner.location(shard,job)/"status.json")
                        assert report["eval_plan_sha256"] == plan["identity_sha256"]
                        assert report["model"]["sha256"] == plan["point"]["receipt"]["sha256"]
                        failures.append(evidence)
                        preferred = vetted.BACKUP if evidence["node"] == vetted.PRIMARY else vetted.PRIMARY
                        del state["jobs"][key]
                        state.pop("eval_terminal",None)
                        commit("retired_verified_zero_action_allocation")
                else:
                    args = ["--time-min=00:35:00","--nodelist="+preferred,
                            str(runner.BASE/"DEVELOPMENT_GPU.sbatch"),key]
                    fresh = runner.submit(args)
                    if fresh:
                        state["jobs"][key] = fresh
                        assigned[fresh] = preferred
                        commit("submitted_candidate_shard")
                time.sleep(30)
        runner.summarize(plan)
        commit("both_fixed_endpoints_independently_verified")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("branch",choices=entry.BRANCHES)
    args = cli.parse_args()
    with patch.object(runner,"dispatch",lambda: dispatch(args.branch)):
        entry.evaluate(args.branch,None)
