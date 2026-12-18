"""Keep stereo evaluation running across zero-action renderer vetoes."""

import fcntl
import os
from pathlib import Path
import time
from unittest.mock import patch

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v294_stereo_action_reader import development as stereo
from v297_renderer_recovery.run import NODES, zero_action_veto

BASE = Path(__file__).resolve().parent
STEREO = stereo.OUT
SCORER = stereo.runner


def recover():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    with (STEREO/"dispatch.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        output = STEREO/"dispatch.json"
        state = read(output)
        assert state["cpu_job"]=="7229363" and observe(state["cpu_job"])==("FAILED","1:0")
        archived = BASE/"original_dispatch.json"
        assert not archived.exists()
        write(archived,state)
        eval_plan,protocol=SCORER.checked()
        assert eval_plan["shared_writes"]==0 and eval_plan["clean_minimum"]==stereo.CLEAN_MINIMUM
        clean=read(SCORER.proof(0))
        slurm_done(clean["job"])
        assert clean["eval_plan_sha256"]==eval_plan["identity_sha256"]
        assert len(clean["rows"])==sum(r["success"] for r in clean["rows"])==20
        history=state.setdefault("zero_action_rgb_attempts",{})
        errors=state.setdefault("unresolved",{})

        def commit(status):
            state.update(utc=now(),cpu_job=os.environ["SLURM_JOB_ID"],status=status,
                         retained_original_dispatch_sha256=sha(archived))
            write(output,state)

        commit("resumed_fixed_development")
        while True:
            for shard in range(1,7):
                key=str(shard)
                if SCORER.proof(shard).is_file() or key in errors:
                    continue
                job=state["jobs"].get(key)
                if job is not None:
                    observed=observe(job)
                    if observed==("COMPLETED","0:0"):
                        SCORER.audit(shard,job,eval_plan,protocol)
                        commit("audited")
                        continue
                    if observed[0] in stereo.reference.LIVE:
                        continue
                    try:
                        receipt=zero_action_veto(shard,job,eval_plan,protocol)
                    except (AssertionError,FileNotFoundError) as error:
                        errors[key]=dict(job=job,terminal=list(observed),reason=str(error))
                        commit("review_required_for_one_shard")
                        continue
                    history.setdefault(key,[]).append(receipt)
                    del state["jobs"][key]
                    commit("verified_zero_action_renderer_veto")
                used={v["node"] for v in history.get(key,[])}
                node=next((node for node in NODES if node not in used),None)
                if node is None:
                    errors[key]=dict(reason="all exact-render nodes vetoed on zero-action attempts",nodes=sorted(used))
                    commit("review_required_for_one_shard")
                    continue
                new=submit(["--time-min=00:35:00","--nodelist="+node,
                            str(stereo.BASE/"DEVELOPMENT_GPU.sbatch"),key])
                if new:
                    state["jobs"][key]=new
                    commit("submitted")
            if all(SCORER.proof(i).is_file() or str(i) in errors for i in range(1,7)):
                break
            time.sleep(25)
        if errors:
            commit("incomplete_preserving_all_valid_shards")
            raise RuntimeError(errors)
        with patch.multiple(stereo.pairing,OUT=STEREO,ASSETS=stereo.ASSETS,ARM=stereo.ARM):
            stereo.pairing.summarize(eval_plan)
        commit("all_fixed_trials_independently_verified")


if __name__=="__main__":
    with patch.multiple(SCORER,BASE=stereo.BASE,OUT=STEREO,PLAN=stereo.PLAN,ARM=stereo.ARM,ASSET_ROOT=stereo.ASSETS):
        recover()
