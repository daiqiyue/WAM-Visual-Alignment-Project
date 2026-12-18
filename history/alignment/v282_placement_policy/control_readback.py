"""Measure the placement target on the existing same-budget native endpoint."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct import production as native_control
from v227_clean_metric_geometry.depth import read
from v229_wrist_depth_policy import prepare as matched
from v278_registered_placement_readout import readout as registered

from . import production, verify


def run():
    import torch
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen

    p = production.checked()
    slurm_done("7213078_0")
    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    job = os.environ["SLURM_JOB_ID"]
    out = production.OUT / f"Control_GPU_{job}"
    out.mkdir()
    base = screen.restore(out/"runtime",screen.checked())
    point = p["control"]
    native = native_control.checked()
    assert point["full_restore_exact"] and point["step"]==15000
    assert read(matched.NATIVE/"completed.json")["point"]==point
    assert load(point["receipt"],base,native)["step"]==15000
    assert fingerprint(base.model)==point["fingerprint"] and base.teacher is None
    project = torch.randn(2048,32,generator=torch.Generator().manual_seed(27601)).cuda()/32**.5
    weights = torch.tensor(p["vision_weight"],device="cuda",dtype=torch.float32)
    final=production.validate(base,p,out,15000,project,weights)
    assert fingerprint(base.model)==point["fingerprint"]
    known=matched.NATIVE/"validation_15000.json"
    assert read(known)["action_windows"]==read(final)["action_windows"]
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],job=job,node=node["NodeList"],
              checkpoint=point["receipt"]["sha256"],raw=str(final),raw_sha256=sha(final),matched_actions=142,
              original_clean_only=True,new_rollouts=0,optimizer_updates=0))


def audit(job):
    slurm_done(job)
    p = production.checked()
    out = production.OUT / f"Control_GPU_{job}"
    result = read(out/"completed.json")
    assert result["plan"]==p["identity_sha256"] and result["checkpoint"]==p["control"]["receipt"]["sha256"]
    assert result["original_clean_only"] and result["new_rollouts"]==result["optimizer_updates"]==0
    assert result["matched_actions"]==142 and result["raw_sha256"]==sha(result["raw"])
    a=read(out/"validation_15000.json")
    start=read(registered.BASE/"verified.json")
    unified=[]
    rounding=[]
    for before,after in zip(start["rows"],a["placement"],strict=True):
        assert before["window"]==after["window"]
        previous=np.asarray(before["true"],dtype=np.float64)
        stored=np.asarray(after["target"],dtype=np.float64)
        np.testing.assert_array_equal(previous.astype(np.float32).astype(np.float64),stored)
        rounding.append(float(np.max(np.abs(previous-stored))))
        mm=1000*float(np.linalg.norm(np.asarray(before["predictions"]["native"])-stored))
        unified.append(dict(window=before["window"],target=after["target"],error_mm=mm))
    placement=verify.paired_placement(dict(placement=unified),a)
    actions=verify.paired_action(read(matched.NATIVE/"initial.json"),a)
    path=production.OUT/"matched_placement_15000.json"
    write(path,dict(utc=now(),plan=p["identity_sha256"],control=result,anchor_source=sha(registered.BASE/"verified.json"),
                    action_vs_anchor=actions,placement_vs_anchor=placement, target_max_storage_delta_m=max(rounding)))
    print(path,placement,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("run","audit"))
    p.add_argument("job",nargs="?")
    a=p.parse_args()
    run() if a.command=="run" else audit(a.job)
