"""Measure the frozen wrist-only prior against the original clean action validation."""

import os
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v124_future_noise_medoid import screen as native
from v166_clean_object_motion_readout.probe import slurm_done
from v217_visual_proprio_reliability import probe as parent
from v217_visual_proprio_reliability.static_work_surface_multi_reader import replace_all_values
from v218_proprio_memory_projection.screen import action_pair, allocation, losses

from .fit import BASE, read
from .policy import prior_from_receipt


MATCH = ROOT / "alignment/v216_contact_direct/production/plan.json"


@torch.no_grad()
def run():
    device=allocation(torch)
    assert "H100" in device["model"]
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    lock=read(BASE/"validation_submission.json")
    assert lock["job"]==os.environ["SLURM_JOB_ID"]
    assert all(sha(f)==h for f,h in lock["sources"].items())
    slurm_done(lock["fit_job"])
    prior,fit=prior_from_receipt()
    source=read(MATCH)
    checkpoint=parent.checked()
    fixed=checkpoint["checkpoint"]
    assert fixed["receipt"]["sha256"]==source["parent_10k"]
    out=BASE/f"GPU_{lock['job']}"
    out.mkdir()
    runtime=native.restore(out/"runtime",native.checked())
    assert load(fixed["receipt"],runtime,read(checkpoint["anchor_plan"]))["step"]==10000
    assert runtime.teacher is None and fingerprint(runtime.model)==fixed["fingerprint"]
    held=Windows("validation")
    rows=[]
    for idx in source["validation_indices"]:
        item=held.get(idx); current=item["current"]; seed=168000+idx
        hidden,meta=runtime.action_conditioning_pass(current,seed)
        assert not meta["GT_future_in_condition"] and meta["camera_order"]==["external","wrist"]
        memory=runtime.memories(hidden,current)
        nominal=action_pair(runtime,item,seed,memory)
        selected=prior.current_mask(current,memory[0].device)
        counts=[]
        if selected is None:
            action=nominal.copy()
        else:
            assert not selected.reshape(2,14,2,14)[1].any() and not selected.reshape(2,14,2,14)[:,:,0].any()
            with replace_all_values(runtime,selected) as counts:
                action=action_pair(runtime,item,seed,memory)
            assert np.array_equal(action_pair(runtime,item,seed,memory),nominal)
        scores=[losses(runtime,values,item) for values in (nominal,action)]
        rows.append(dict(key=item["key"],task=item["task_index"],native=scores[0],candidate=scores[1],
                         cells=int(selected.sum()) if selected is not None else 0,changes=counts,
                         first_four_xyz_rms=float(np.sqrt(np.mean((action[:4,:3]-nominal[:4,:3])**2))),
                         action_changed=bool(not np.array_equal(action,nominal))))
    assert fingerprint(runtime.model)==fixed["fingerprint"] and len(rows)==142
    averages={name:[mean(r[name][i] for r in rows) for i in range(2)] for name in ("native","candidate")}
    accept=all(b<=1.03*a for a,b in zip(averages["native"],averages["candidate"],strict=True)) and any(r["action_changed"] for r in rows)
    write(out/"completed.json",dict(utc=now(),job=lock["job"],fixture=fixed["receipt"]["sha256"],device=device,
          only_clean_validation=True,mean_full_and_first_four_mae=averages,candidate_supported=accept,
          train_or_checkpoint_updates=0,scored_rollouts=0,outputs_are_clean_offline=True,rows=rows,
          source_sha256={str(f):sha(f) for f in (fit,MATCH,Path(__file__))}))
    print("POSE_WORKSPACE_CLEAN_ACTIONS",averages,accept,flush=True)


if __name__ == "__main__":
    run()
