"""Probe soft bias and its neutral mask under identical clean actions and seeds."""

import os
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from v6.data import Windows
from v33.common import now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v124_future_noise_medoid import screen as native
from v166_clean_object_motion_readout.probe import slurm_done
from v217_visual_proprio_reliability import probe as parent
from v218_proprio_memory_projection.screen import action_pair, allocation, losses
from v224_pose_surface_prior.fit import read
from v224_pose_surface_prior.policy import prior_from_receipt
from v224_pose_surface_prior.validate_gpu import MATCH

from .bias import WEIGHT, workspace_attention


BASE=Path(__file__).resolve().parent


@torch.no_grad()
def run():
    device=allocation(torch)
    assert "H100" in device["model"]
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    lock=read(BASE/"validation_submission.json")
    assert lock["job"]==os.environ["SLURM_JOB_ID"] and lock["fixed_odds_factor"]==WEIGHT
    assert all(sha(f)==h for f,h in lock["sources"].items())
    slurm_done(lock["fit_job"])
    prior,fit=prior_from_receipt()
    source=read(MATCH)
    base=parent.checked()
    point=base["checkpoint"]
    assert point["receipt"]["sha256"]==source["parent_10k"]
    out=BASE/f"GPU_{lock['job']}"
    out.mkdir()
    rt=native.restore(out/"runtime",native.checked())
    assert load(point["receipt"],rt,read(base["anchor_plan"]))["step"]==10000
    assert fingerprint(rt.model)==point["fingerprint"] and rt.teacher is None
    held=Windows("validation")
    rows=[]
    for idx in source["validation_indices"]:
        item=held.get(idx); current=item["current"]; seed=168000+idx
        hidden,meta=rt.action_conditioning_pass(current,seed)
        assert not meta["GT_future_in_condition"] and meta["camera_order"]==["external","wrist"]
        memory=rt.memories(hidden,current)
        standard=action_pair(rt,item,seed,memory)
        mask=prior.current_mask(current,memory[0].device)
        neutral=candidate=standard
        count=0
        if mask is not None:
            count=int(mask.sum())
            with workspace_attention(rt,mask,1.) as zero:
                neutral=action_pair(rt,item,seed,memory)
            with workspace_attention(rt,mask) as reads:
                candidate=action_pair(rt,item,seed,memory)
            assert zero==[0]*4 and reads==[8*count]*4
            assert np.array_equal(standard,action_pair(rt,item,seed,memory))
        rows.append(dict(key=item["key"],task=item["task_index"],cells=count,
                         native=losses(rt,standard,item),neutral=losses(rt,neutral,item),candidate=losses(rt,candidate,item),
                         zero_delta=float(np.max(np.abs(standard-neutral))),
                         candidate_delta=float(np.max(np.abs(candidate-neutral))),
                         changed_binary_gripper=int(np.count_nonzero(candidate[:,6]!=neutral[:,6]))))
    assert fingerprint(rt.model)==point["fingerprint"] and len(rows)==142
    averages={k:[mean(row[k][i] for row in rows) for i in range(2)] for k in ("native","neutral","candidate")}
    small_numeric_effect=all(r["zero_delta"]<1e-3 for r in rows)
    admitted=(small_numeric_effect and all(b<=1.03*a for a,b in zip(averages["native"],averages["candidate"],strict=True))
              and any(r["candidate_delta"]>0 for r in rows))
    write(out/"completed.json",dict(utc=now(),job=lock["job"],fixture=point["receipt"]["sha256"],device=device,
          only_clean_validation=True,mean_full_and_first_four_mae=averages,candidate_supported=admitted,
          backend_exact_all_windows=all(r["zero_delta"]==0 for r in rows),factor=WEIGHT,
          train_or_checkpoint_updates=0,scored_rollouts=0,outputs_are_clean_offline=True,rows=rows,
          source_sha256={str(f):sha(f) for f in (fit,MATCH,Path(__file__))}))
    print("WORKSPACE_ATTENTION_CLEAN_ACTIONS",averages,admitted,flush=True)


if __name__=="__main__": run()
