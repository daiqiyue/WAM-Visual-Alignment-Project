"""Measure actual RGB differences at repeated, action-free official resets."""

from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import importlib
import multiprocessing as mp
import os

import numpy as np
import torch

from v33.common import now, sha, write

from . import paired_coc as base
from .paired_anchored import AnchorCaptured, checked, inputs


ROOT = base.BASE / "rgb_reset_probe"
CASES = ("plus_t02_c0_v0_i07", "plus_t00_c0_v1_i07", "clean_t02_i07")


def render(pipe,suite,folder,mode,contract):
    name,entry=("run_diagnostic","rollout") if suite=="clean" else ("evaluate_plus","run")
    module=importlib.import_module(name)
    original=getattr(module,entry)
    def capture_rollout(proxy,spec,destination,**kwargs):
        dest=Path(destination)
        kwargs["record_video"]=False
        def capture(current,seed):
            assert seed==7
            np.savez_compressed(dest/"first.npz",image=current.image,wrist=current.wrist_image,proprio=current.proprio)
            state=np.load(dest/"initial_sim_state.npy",allow_pickle=False)
            write(dest/"fingerprints.json",inputs(current,state))
            raise AnchorCaptured()
        try:
            with patch.object(proxy,"action",capture):
                original(proxy,spec,dest,**kwargs)
        except AnchorCaptured:
            assert np.load(dest/"actions.npy",allow_pickle=False).size==0
            return {"policy_actions":0}
        raise RuntimeError("Unexpected policy-free trial completion")
    with patch.object(module,entry,capture_rollout):
        base.render_compact(pipe,suite,folder,mode,contract)


def difference(a,b):
    assert a.shape==b.shape==(256,256,3) and a.dtype==b.dtype==np.uint8
    delta=np.abs(a.astype(np.int16)-b.astype(np.int16))
    return dict(mean=float(delta.mean()),max=int(delta.max()),changed_pixels=int(np.any(delta>0,axis=2).sum()),
                pixels_over_two=int(np.any(delta>2,axis=2).sum()))


def run():
    gpu=base.allocation(torch); assert gpu["model"]=="NVIDIA L40S"
    torch.set_num_threads(8)
    p,_=checked()
    _,protocol=base.evaluation.checked()
    assert p["historical_protocol"]==protocol["identity_sha256"]
    by_id={r["case_id"]:r for r in protocol["cases"]}
    job=os.environ["SLURM_JOB_ID"]
    out=ROOT/f"GPU_{job}"
    out.mkdir()
    report=dict(utc=now(),job=job,device=gpu,official_cases=list(CASES),policy_actions=0,scored_rollouts=0,
                source_sha256=sha(Path(__file__)),startup_implementation_sha256=sha(ROOT/"PROBE_GPU.sbatch"),cases={})
    context=mp.get_context("spawn")
    captured={cid:[] for cid in CASES}
    probes=[cid for cid in CASES if by_id[cid]["suite"]=="plus"]
    for suite,ids in (("plus",probes),("clean",[cid for cid in CASES if by_id[cid]["suite"]=="clean"])):
        for worker_index in range(2):
            parent,child=context.Pipe()
            worker=context.Process(target=render,args=(child,suite,str(out/f"{suite}_{worker_index}"),"same_reset_measurement",str(base.CONTRACT)))
            worker.start();child.close()
            try:
                for _ in range(5):
                    for cid in ids:
                        with TemporaryDirectory(prefix="rgb_reset_measure_") as tmp:
                            d=Path(tmp);case=by_id[cid]
                            parent.send(("trial",case["spec"],tmp))
                            assert parent.poll(180)
                            assert parent.recv()==("result",{"policy_actions":0})
                            raw=base.read(d/"raw_initial_state_guard.json")
                            assert raw["passed"] and raw["canonical_float64_sha256"]==p["archived_official_raw_initials"][cid]["raw_initial_state_sha256"]
                            fp=base.read(d/"fingerprints.json")
                            old=base.read(case["canonical_start_reference"])
                            assert fp["proprio_sha256"]==old["proprio_sha256"] and fp["instruction"]==old["instruction"]
                            with np.load(d/"first.npz",allow_pickle=False) as pixels:
                                captured[cid].append((worker_index,fp,{k:pixels[k] for k in ("image","wrist")}))
            finally:
                base.stop_renderer(worker,parent)
            assert worker.exitcode==0
    for cid,rows in captured.items():
        assert len(rows)==10
        pairs=[]
        for i,j in combinations(range(len(rows)),2):
            a,af,ai=rows[i];b,bf,bi=rows[j]
            same_physics=af["post_warmup_simulator_state_sha256"]==bf["post_warmup_simulator_state_sha256"]
            pairs.append(dict(indices=[i,j],same_worker=a==b,same_physics=same_physics,
                              frames={k:difference(ai[k],bi[k]) for k in ai}))
        path=out/f"{cid}_reset_pixels.npz"
        np.savez_compressed(path,image=np.asarray([r[2]["image"] for r in rows]),wrist=np.asarray([r[2]["wrist"] for r in rows]))
        report["cases"][cid]=dict(policy_free_resets=len(rows),fingerprints=[r[1] for r in rows],
                                  pixel_archive=str(path),pixel_sha256=sha(path),paired_differences=pairs)
    write(out/"completed.json",report)
    print(out,flush=True)


if __name__=="__main__":
    run()
