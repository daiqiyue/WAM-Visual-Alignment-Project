"""Resume fixed evaluation shards after a verified zero-action RGB reset failure."""

from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import time
from unittest.mock import patch

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v121_adapter_interpolation import evaluation as reference
from v133_new_visual_motion import development as scorer
from v227_clean_metric_geometry.depth import read
from v292_capacity_recovery import run as capacity_recovery

BASE = Path(__file__).resolve().parent
SUBMISSIONS = BASE/"submissions.json"
NODES = ("compute-node","compute-node","compute-node")


def zero_action_veto(shard,job,plan,protocol):
    path = scorer.location(shard,job)/"status.json"
    info = read(path)
    assert info["status"]=="infrastructure_error" and info["phase"]=="reset"
    assert info["job"]==job and info["eval_plan_sha256"]==plan["identity_sha256"]
    assert not info["results"] and info["no_outcome_imputed"] and "Canonical renderer reset mismatch" in info["error"]
    progress = path.parent/"reset/progress.json"
    attempt = read(progress)
    assert attempt["policy_actions"]==0
    failures = [r for r in attempt["rows"] if not r["passed"]]
    assert failures and all(r["fields_exact"]["proprio_sha256"] and r["fields_exact"]["instruction"]
                            and r["fields_exact"]["post_warmup_simulator_state_sha256"] for r in failures)
    assert not (scorer.OUT/"evaluation_claims"/scorer.ARM/f"shard{shard}").exists()
    budget = scorer.OUT/"budget.json"
    assert not budget.exists() or all(x["job"]!=job for x in read(budget)["active"].values())
    for c in reference.cases_for_shard(protocol,shard):
        assert not (scorer.ASSET_ROOT/"rollouts"/c["suite"]/c["case_id"]).exists()
    return dict(job=job,node=info["node"],policy_actions=0,sources={str(f):sha(f) for f in (path,progress)})


def dispatch():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    output = scorer.OUT/"dispatch.json"
    scorer.OUT.mkdir(exist_ok=True)
    with (scorer.OUT/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state = read(output) if output.exists() else dict(jobs={})
        history = state.setdefault("zero_action_rgb_attempts",{})
        state.pop("eval_terminal",None)

        def commit(status):
            state.update(utc=now(),status=status,cpu_job=os.environ["SLURM_JOB_ID"])
            write(output,state)

        if not scorer.PLAN.is_file():
            train = read(scorer.TRAIN/"submission.json")["training_job"]
            assert observe(train)==("COMPLETED","0:0")
            scorer.freeze(train)
        plan,protocol = scorer.checked()
        commit("checking_fixed_shards")
        for shard in range(7):
            key = str(shard)
            while not scorer.proof(shard).is_file():
                job = state["jobs"].get(key)
                if job is not None:
                    observed = observe(job)
                    if observed==("COMPLETED","0:0"):
                        scorer.audit(shard,job,plan,protocol)
                        commit("independently_verified_shard")
                        break
                    if observed[0] not in reference.LIVE:
                        try:
                            check = zero_action_veto(shard,job,plan,protocol)
                        except BaseException:
                            commit("nonrecoverable_attempt_preserved")
                            raise
                        history.setdefault(key,[]).append(check)
                        del state["jobs"][key]
                        commit("zero_action_rgb_failure_preserved")
                        continue
                else:
                    excluded = {r["node"] for r in history.get(key,[])}
                    available = [node for node in NODES if node not in excluded]
                    if not available:
                        commit("all_exact_nodes_exhausted_for_this_shard")
                        raise RuntimeError((shard, excluded))
                    next_job = submit(["--time-min=00:35:00","--nodelist="+available[0],
                                       str(scorer.BASE/"DEVELOPMENT_GPU.sbatch"),key])
                    if next_job is not None:
                        state["jobs"][key] = next_job
                        commit("submitted_candidate_shard")
                time.sleep(25)
            proof = read(scorer.proof(shard))
            assert proof["eval_plan_sha256"]==plan["identity_sha256"] and str(proof["job"])==state["jobs"][key]
            assert observe(proof["job"])==("COMPLETED","0:0")
        assert all(scorer.native10k.proof("matched_native",i).is_file() for i in range(7))
        scorer.summarize(plan)
        commit("both_fixed_endpoints_independently_verified")


def run():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("dispatch","finalize","publish"))
    cli.add_argument("branch")
    args = cli.parse_args()
    with patch.object(capacity_recovery,"SUBMISSIONS",SUBMISSIONS),patch.object(scorer,"dispatch",dispatch):
        getattr(capacity_recovery,args.stage)(args.branch)


if __name__=="__main__":
    run()
