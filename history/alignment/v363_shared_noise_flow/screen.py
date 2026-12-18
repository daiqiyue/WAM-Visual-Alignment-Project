"""Verify both source policies and select a flow composition using clean only."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import monotonic
import os

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v218_proprio_memory_projection.screen import losses
from v227_clean_metric_geometry.depth import read
from v326_native_wrist_checkpoint_mix import mix

from .coupled import Coupled, physical


BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
ALPHAS=(.25,.5,.75)
REFERENCE_JOB="7232182"


def freeze():
    prior=mix.checked()
    slurm_done(REFERENCE_JOB)
    assert prior["original_clean_only"] and prior["no_plus_inputs"] and len(prior["validation"])==142
    files = (*[BASE/f for f in ("screen.py","coupled.py","SCREEN_GPU.sbatch","SCREEN_CPU.sbatch")],
             mix.PLAN,Path(mix.__file__),mix.BASE/"verified.json", ROOT/"phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py")
    p=dict(utc=now(),source_plan=prior["identity_sha256"],original_clean_only=True,new_model_updates=0,
           validation=prior["validation"],fractions=ALPHAS,primary="episode mean normalized first-four MAE",
           score_all_fixed_development_after_qualification=True,uses_same_action_noise=True,
           action_average_clean_control=True,sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    print("FIXED_CLEAN_FLOW_SCREEN",len(p["validation"]),p["fractions"],flush=True)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    assert p["original_clean_only"] and p["new_model_updates"]==0
    assert mix.checked()["identity_sha256"]==p["source_plan"]
    return p


def run():
    import torch
    from v6.data import Windows
    from v259_gallery_attention import probe
    from wrappers.models import CurrentObservation

    node=allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p,source=checked(),mix.checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    runtime=mix.native.restored(out,{"checkpoint":source["native"]["receipt"]["sha256"]},source["native"],probe.checked())
    x=Coupled(runtime,source)
    stats=runtime.adapter.stats
    with torch.no_grad():
        for key,fraction in (("anchor",0.),("donor",1.)):
            ref=source["fixture"][key]
            assert sha(ref["obs"])==ref["obs_sha256"] and sha(ref["actions"])==ref["action_sha256"]
            with np.load(ref["obs"],allow_pickle=False) as a:
                current=CurrentObservation(a["image"],a["wrist_image"],a["proprio"],str(a["instruction"].item()))
            old=np.load(ref["actions"],allow_pickle=False)[:8].copy()
            old[:,6]=old[:,6]<0
            np.testing.assert_array_equal(x.action(current,ref["seed"],fraction),old)
            print("FLOW_ENDPOINT_EXACT",key,flush=True)
        data=Windows("validation")
        entries=[]
        for i in p["validation"]:
            sample=data.get(i)
            assert sample["split"]=="validation"
            current=sample["current"]
            seed=168000+i
            start=monotonic()
            cpu,gpu=torch.get_rng_state(),torch.cuda.get_rng_state()
            obs=x.observations(current,seed)
            a,b=(x.sample(current,seed,obs,z) for z in (0.,1.))
            base_scores={k:losses(runtime,physical(v,stats),sample) for k,v in (("v184",a),("v119",b))}
            result={}
            for frac in p["fractions"]:
                composed=physical(x.sample(current,seed,obs,frac),stats)
                final=physical(torch.lerp(a.float(),b.float(),frac),stats)
                result[str(frac)]=dict(flow=losses(runtime,composed,sample),
                                       action_average=losses(runtime,final,sample),
                                       first_chunk_changed=not np.array_equal(physical(a,stats),composed))
            assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
            entries.append(dict(index=i,episode=sample["episode_index"],key=sample["key"],
                                base=base_scores,mixtures=result,seconds=monotonic()-start))
            if len(entries)%20==0:
                print("ACTUAL_CLEAN_SHARED_FLOW",len(entries),flush=True)
        assert x.weights.mode=="anchor" and x.weights.fingerprint(runtime.model)==source["native"]["fingerprint"]
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],node=node["NodeList"],
          original_policies_reproduced=True,private_results=True,optimizer_updates=0,plus_read=0,rows=entries))


def audit(job):
    slurm_done(job)
    p=checked()
    source=BASE/f"GPU_{job}/completed.json"
    d=read(source)
    assert d["plan"]==p["identity_sha256"] and d["original_policies_reproduced"] and d["optimizer_updates"]==d["plus_read"]==0
    rows=d["rows"]
    assert len(rows)==142 and [r["index"] for r in rows]==p["validation"]
    by_episode=defaultdict(list)
    for r in rows:
        by_episode[r["episode"]].append([*r["base"].values(),*[r["mixtures"][str(a)][key]
           for a in p["fractions"] for key in ("flow","action_average")]])
    matrix=np.stack([np.mean(x,axis=0) for x in by_episode.values()])
    assert matrix.shape==(71,8,2) and np.isfinite(matrix).all()
    avg=matrix.mean(0)
    a=min(range(len(p["fractions"])),key=lambda j:(avg[2+2*j,1],avg[2+2*j,0],j))
    selected=p["fractions"][a]
    steps=["v184","v119",*[f"{key}_{f}" for f in p["fractions"] for key in ("flow","action_average")]]
    scores={s:dict(whole=float(x[0]),first_four=float(x[1])) for s,x in zip(steps,avg,strict=True)}
    out=BASE/"verified.json"
    assert not out.exists()
    write(out,dict(utc=now(),plan=p["identity_sha256"],job=job,source=str(source),source_sha256=sha(source),
          only_original_clean=True,no_plus_read=True,no_model_updates=True,validation_episodes=71,validation_windows=142,
          selected=selected,scores=scores,paired_chunk_changes=sum(r["mixtures"][str(selected)]["first_chunk_changed"] for r in rows),
          median_seconds_all_clean_controls=float(np.median([r["seconds"] for r in rows]))))
    print("CLEAN_FLOW_SELECTED",selected,scores,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run","audit"))
    parser.add_argument("args",nargs="*")
    args=parser.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[args.stage](*args.args)
