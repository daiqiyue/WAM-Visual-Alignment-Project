"""Measure frozen teacher stability around the same target and phase before grasping."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v325_temporal_background_causality import slots
from v330_current_background_components import components
from v332_spatial_teacher_transfer import probe as teachers
from v331_current_spatial_edges.objective import OFFSETS


BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
REGIONS=("full","target","context")
MODEL_NAMES=("v2","v3")


def freeze():
    replay=slots.checked()
    original=teachers.checked()
    verified=teachers.BASE/"verified.json"
    accepted=read(verified)
    assert accepted["plan"]==original["identity_sha256"] and accepted["no_fit"]
    execution=components.BASE/"verified.json"
    scope=read(execution)
    assert scope["measured_pairs"]==80 and scope["new_rollouts"]==scope["training_updates"]==0
    assert len(replay["pairs"])==40 and set(replay["leads"])=={16,32}
    files=(Path(__file__),BASE/"GPU.sbatch",BASE/"CPU.sbatch",slots.PLAN,Path(slots.__file__),
           teachers.PLAN,Path(teachers.__file__),verified,execution,
           teachers.DINO/"model.safetensors",teachers.DINO3/"model.safetensors")
    p=dict(utc=now(),source_replay=replay["identity_sha256"],leads=replay["leads"],regions=REGIONS,
           old_development_background_only=True,training_updates=0,new_rollouts=0,
           rule="edge weights use max endpoint coverage on current true target; context uses its complementary weights",
           motion_reference="same clean trajectory, exactly 16 steps between the two registered pregrasp times",
           sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    assert p["source_replay"]==slots.checked()["identity_sha256"]
    return p


def edge_weights(coverage):
    coverage=np.asarray(coverage,dtype=float)
    assert coverage.shape==(2,14,14) and np.isfinite(coverage).all()
    assert (0<=coverage).all() and (coverage<=1).all()
    values=[]
    for span in OFFSETS:
        values.extend((np.maximum(coverage[:,span:,:],coverage[:,:-span,:]),
                       np.maximum(coverage[:,:,span:],coverage[:,:,:-span])))
    x=np.concatenate([v.reshape(2,-1) for v in values],axis=-1)
    return {"full":np.ones_like(x),"target":x,"context":1.-x}


def weighted_rms(x,y,weights):
    delta=np.square(x.astype(float)-y.astype(float))
    assert delta.shape==(2,672) and np.isfinite(delta).all()
    return {region:[float(np.sqrt((d*w).sum()/w.sum())) if w.sum()>0 else None
                    for d,w in zip(delta,weights[region],strict=True)] for region in REGIONS}


def render(part,suite,tmp):
    source=slots.checked()
    with patch.multiple(slots,BASE=BASE,checked=lambda:source):
        slots.render(part,suite,tmp)


def run(part):
    import torch
    from wrappers.models import CurrentObservation

    allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    source=slots.checked()
    _,_,starts,archive=slots.replay.inputs(source["snapshot"])
    original=read(slots.parent.OLD_ACTIONS)["rows"]
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    results={}
    with TemporaryDirectory(dir="/tmp",prefix="spatial_pregrasp_") as tmp:
        for suite in ("clean","plus"):
            subprocess.run([sys.executable,"-B","-u","-m",__spec__.name,"render",part,suite,tmp],check=True)
        receipts={str(f):sha(f) for suite in ("clean","plus") for f in (out/suite).glob("*.json")
                  if f.stem in source["archive_render"]}
        assert len(receipts)==30 and all(source["sources"][source["archive_render"][Path(f).stem]]==h for f,h in receipts.items())
        models={name:teachers.model_loader(name) for name in MODEL_NAMES}
        for case in source["parts"][part]:
            anchor=source["pairs"][case]
            instruction=starts["cases"][case]["actual"]["instruction"]
            assert instruction==starts["cases"][anchor]["actual"]["instruction"]
            with (np.load(Path(tmp)/f"{anchor}.npz",allow_pickle=False) as a,
                  np.load(Path(tmp)/f"{case}.npz",allow_pickle=False) as b):
                keys=(16,32)
                for lead in keys:
                    slots.regional.check_pair((a,b),out,anchor,case,lead,original[f"{case}:{lead}"],source,archive)
                features={}
                for name,model in models.items():
                    features[name]={(phase,t):model(CurrentObservation(*(z[f"{t}_{k}"] for k in ("image","wrist","pose")),
                                                                       instruction))["edge_magnitude"]
                                    for phase,z in (("clean",a),("plus",b)) for t in keys}
                for lead in keys:
                    masks=a[f"{lead}_masks"]
                    assert masks.shape==(2,256,256)
                    coverage=np.stack([slots.regional.grid.coverage_grid(mask) for mask in masks])
                    assert coverage.shape==(2,14,14) and coverage.dtype==np.uint16
                    weights=edge_weights(coverage/65535.)
                    metrics={}
                    for name,f in features.items():
                        current,other=f["clean",lead],f["clean",48-lead]
                        metrics[name]=dict(background=weighted_rms(current,f["plus",lead],weights),
                                           clean_motion=weighted_rms(current,other,weights))
                    key=f"{case}:{lead}"
                    results[key]=dict(case=case,task=original[key]["task"],lead=lead,
                                      roi_weight=weights["target"].sum(1).tolist(),metrics=metrics)
            if len(results)%10==0:
                print("FROZEN_PREGRASP_TEACHER_PAIRS",part,len(results),flush=True)
    assert len(results)==40
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],part=part,rows=results,
          render_receipts=receipts,new_rollouts=0,training_updates=0,temporary_images_deleted=not Path(tmp).exists()))


def audit(*jobs):
    p=checked()
    source=slots.checked()
    all_rows,files={},{}
    for j in jobs:
        slurm_done(j)
        f=BASE/f"GPU_{j}/completed.json"
        raw=read(f)
        assert raw["plan"]==p["identity_sha256"] and raw["temporary_images_deleted"]
        assert raw["new_rollouts"]==raw["training_updates"]==0
        part=raw["part"]
        assert set(raw["rows"])=={f"{c}:{t}" for c in source["parts"][part] for t in source["leads"]}
        assert not all_rows.keys()&raw["rows"].keys() and len(raw["render_receipts"])==30
        assert all(sha(f)==h for f,h in raw["render_receipts"].items())
        all_rows.update(raw["rows"])
        files[str(f)]=sha(f)
    assert len(all_rows)==80
    fields={}
    for t in p["leads"]:
        cohort=[r for r in all_rows.values() if r["lead"]==t]
        assert len(cohort)==40
        fields[t]={}
        for name in REGIONS:
            by_view={}
            for index,view in enumerate(("external","wrist")):
                comparisons=[]
                for r in cohort:
                    a,b=(r["metrics"][k] for k in MODEL_NAMES)
                    reference=[data["clean_motion"][name][index] for data in (a,b)]
                    if any(x is None or x<1e-5 for x in reference):
                        continue
                    drift=[data["background"][name][index] for data in (a,b)]
                    comparisons.append((r["task"],drift,reference))
                assert comparisons
                tasks=np.array([kg[0] for kg in comparisons])
                drift,move=(np.array([kg[i] for kg in comparisons]) for i in (1,2))
                ratio=drift/move
                by_view[view]=dict(pairs=len(comparisons),background_median=np.median(drift,axis=0).tolist(),
                                   motion_median=np.median(move,axis=0).tolist(),ratio_median=np.median(ratio,axis=0).tolist(),
                                   v3_minus_v2_task_interval=teachers.task_interval(ratio[:,1]-ratio[:,0],tasks))
            fields[t][name]=by_view
    dest=BASE/"verified.json"
    assert not dest.exists()
    write(dest,dict(utc=now(),plan=p["identity_sha256"],summary=fields,rows=all_rows,
                    teachers=MODEL_NAMES,train_updates=0,new_rollouts=0,old_dev_only=True,sources=files))
    print(fields,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","render","run","audit"))
    cli.add_argument("args",nargs="*")
    a=cli.parse_args()
    {"freeze":freeze,"render":render,"run":run,"audit":audit}[a.stage](*a.args)
