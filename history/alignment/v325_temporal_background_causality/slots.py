"""Isolate background-driven action changes in native current/future reader slots."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import subprocess
import sys

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v250_background_pregrasp_replay import render_and_score as replay
from v261_gallery_same_state import diagnose as parent
from v273_wrist_region_action_causality import diagnose as regional
from v277_wrist_action_direction.analyze import decomposition


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
PREVIOUS_REGION = regional.BASE / "GPU_7225642/completed.json"
OLD_RENDER = replay.BASE / "GPU_7222321"
MEMORY = np.arange(784).reshape(2, 14, 2, 14)
INDICES = dict(current_both=MEMORY[0].ravel(),future_both=MEMORY[1].ravel(),
               current_external=MEMORY[0,:,0,:].ravel(),current_wrist=MEMORY[0,:,1,:].ravel(),
               future_external=MEMORY[1,:,0,:].ravel(),future_wrist=MEMORY[1,:,1,:].ravel(),
               external_both=MEMORY[:,:,0,:].ravel(),wrist_both=MEMORY[:,:,1,:].ravel(),all=MEMORY.ravel())


def fixture():
    paths = ("current_external", "current_wrist", "future_external", "future_wrist")
    groups = [INDICES[k] for k in paths]
    assert all(len(x)==196 for x in groups) and np.array_equal(np.sort(np.concatenate(groups)),np.arange(784))
    assert np.array_equal(INDICES["current_wrist"],regional.WRIST)
    assert np.array_equal(INDICES["future_wrist"],regional.WRIST+392)
    assert np.array_equal(INDICES["current_both"],np.arange(392))


def freeze():
    fixture()
    old=regional.checked()
    accepted=read(regional.RESULT)
    assert accepted["plan"]==old["identity_sha256"] and accepted["digest"]==sha(PREVIOUS_REGION) and len(accepted["rows"])==80
    seq,fixed,_,_=replay.inputs(old["snapshot"])
    assert seq["identity_sha256"]==old["renderer"] and fixed["matched_pairs"]==old["pairs"]
    parts={str(k):[c for c,anchor in old["pairs"].items() if fixed["episodes"][anchor]["task"]%2==k] for k in (0,1)}
    assert [len(items) for items in parts.values()]==[20,20]
    proofs={c: str(OLD_RENDER/suite/f"{c}.json") for suite,cases in (("clean",fixed["episodes"]),("plus",old["pairs"])) for c in cases}
    files=(Path(__file__),BASE/"GPU.sbatch",BASE/"CPU.sbatch",regional.PLAN,regional.RESULT,PREVIOUS_REGION,
           parent.OLD_ACTIONS,parent.OLD_LOCALIZATION,Path(replay.__file__),
           BASE.parent/"v316_frozen_fixture_probe_integrity/run.py",*map(Path,proofs.values()))
    p=dict(utc=now(),snapshot=old["snapshot"],renderer=old["renderer"],checkpoint=old["checkpoint"],
           pairs=old["pairs"],leads=old["leads"],parts=parts,archive_render=proofs,
           token_positions={a:v.tolist() for a,v in INDICES.items()},optimizer_updates=0,new_rollouts=0,
           primary="equal-count current (392) versus noise-derived future (392) memory, same physical state and seed",
           metrics="first-four XYZ RMS from native clean plan and signed direction of recovery, grouped by task",
           use="old exposed background cases for frozen diagnosis only; clean hybrid memory never appears at deployment",
           sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def render(part,suite,tmp):
    p=checked(); seq,fixed,starts,archive=replay.inputs(p["snapshot"])
    pairs={c:p["pairs"][c] for c in p["parts"][part]}
    episodes={x:fixed["episodes"][x] for x in dict.fromkeys(pairs.values())}
    only=dict(fixed,matched_pairs=pairs,episodes=episodes)
    with patch.multiple(replay,BASE=BASE,inputs=lambda _: (seq,only,starts,archive)):
        replay.render(p["snapshot"],suite,tmp)


def score(part,tmp,out,p,starts,archive,rt):
    import torch
    from wrappers.models import CurrentObservation

    original=read(parent.OLD_ACTIONS)["rows"]
    earlier=read(PREVIOUS_REGION)["rows"]
    known,rows={},{}
    for case in p["parts"][part]:
        anchor=p["pairs"][case]
        ins=starts["cases"][case]["actual"]["instruction"]
        assert ins==starts["cases"][anchor]["actual"]["instruction"]
        with (np.load(tmp/f"{anchor}.npz",allow_pickle=False) as a, np.load(tmp/f"{case}.npz",allow_pickle=False) as b):
            for lead in p["leads"]:
                key=f"{case}:{lead}"
                rec=original[key]
                regional.check_pair((a,b),out,anchor,case,lead,rec,p,archive)
                clean,plus=(CurrentObservation(*(z[f"{lead}_{k}"] for k in ("image","wrist","pose")),ins) for z in (a,b))
                seed=rec["seed"]
                if (anchor,lead) not in known:
                    known[anchor,lead]=regional.memory(rt,clean,seed)
                cm=known[anchor,lead]
                pm=regional.memory(rt,plus,seed)
                raw=regional.action(rt,plus,seed,pm)
                np.testing.assert_array_equal(raw,np.asarray(rec["blocks"]["ood"]))
                results={k:regional.action(rt,plus,seed,regional.swap(cm,pm,idx)).tolist() for k,idx in INDICES.items()}
                np.testing.assert_array_equal(results["all"],rec["blocks"]["clean"])
                if "entire_wrist" in earlier[key]["actions"]:
                    np.testing.assert_array_equal(results["current_wrist"],earlier[key]["actions"]["entire_wrist"])
                norms={}
                for arm in ("current_external","current_wrist","future_external","future_wrist"):
                    idx=torch.as_tensor(INDICES[arm].copy(),device=pm[0].device)
                    reference=[m.index_select(1,idx).float() for m in cm]
                    received=[m.index_select(1,idx).float() for m in pm]
                    norms[arm]=[(float((x-y).square().mean().sqrt()),float(x.square().mean().sqrt())) for x,y in zip(reference,received,strict=True)]
                rows[key]=dict(case=case,task=rec["task"],lead=lead,physics=rec["exact_physics"],seed=seed,
                               current_wrist_anchor="entire_wrist" in earlier[key]["actions"],
                               actions=dict(ood=raw.tolist(),**results),memory_rms_deltas=norms)
        if len(rows)%10==0:
            print("TEMPORAL_ACTION_MEASUREMENTS",part,len(rows),flush=True)
    return rows


def run(part):
    import torch
    from v259_gallery_attention import probe
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation(); assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked(); _,_,starts,archive=replay.inputs(p["snapshot"])
    spec=probe.checked(); point=spec["source_checkpoint"]
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}";out.mkdir()
    with TemporaryDirectory(dir="/tmp",prefix="temporal_background_") as tmp:
        for suite in ("clean","plus"):
            subprocess.run([sys.executable,"-B","-u","-m","v325_temporal_background_causality.slots","render",part,suite,tmp],check=True)
        receipts={str(f):sha(f) for suite in ("clean","plus") for f in (out/suite).glob("*.json") if f.stem in p["archive_render"]}
        assert len(receipts)==30 and all(p["sources"][p["archive_render"][Path(f).stem]]==h for f,h in receipts.items())
        rt=regional.restored(out,p,point,spec)
        fingerprint=FrozenCheckpointFingerprint()
        assert fingerprint(rt.model)==point["fingerprint"] and len(fingerprint.parameters)==336
        rt.model.requires_grad_(False)
        with torch.no_grad():
            rows=score(part,Path(tmp),out,p,starts,archive,rt)
        assert len(rows)==40 and fingerprint(rt.model)==point["fingerprint"]
    write(out/"completed.json",dict(plan=p["identity_sha256"],part=part,rows=rows,render_receipts=receipts,
        new_rollouts=0,optimizer_updates=0,temporary_images_deleted=not Path(tmp).exists()))


def xyz(actions):
    x=np.asarray(actions,dtype=float)
    assert x.shape==(8,7) and np.isfinite(x).all()
    return x[:4,:3].ravel()


def audit(*jobs):
    p=checked(); original=read(parent.OLD_ACTIONS)["rows"]; prior=read(PREVIOUS_REGION)["rows"]
    rows,sources={},{}
    for job in jobs:
        slurm_done(job)
        source=BASE/f"GPU_{job}/completed.json"; data=read(source)
        assert data["plan"]==p["identity_sha256"] and data["temporary_images_deleted"] and data["optimizer_updates"]==data["new_rollouts"]==0
        assert set(data["rows"])=={f"{c}:{t}" for c in p["parts"][data["part"]] for t in p["leads"]}
        assert len(data["render_receipts"])==30 and all(sha(f)==h for f,h in data["render_receipts"].items())
        assert not rows.keys()&data["rows"].keys()
        rows.update(data["rows"]);sources[str(source)]=sha(source)
    assert set(rows)==set(original)==set(prior) and len(rows)==80
    records=[]
    for key,r in rows.items():
        old=original[key]
        assert r["seed"]==old["seed"] and r["physics"]==old["exact_physics"] and r["actions"]["all"]==old["blocks"]["clean"]
        assert r["actions"]["ood"]==old["blocks"]["ood"]
        if r["current_wrist_anchor"]:
            assert r["actions"]["current_wrist"]==prior[key]["actions"]["entire_wrist"]
        baseline=xyz(r["actions"]["ood"]); goal=xyz(r["actions"]["all"])-baseline
        change={mode:xyz(a)-baseline for mode,a in r["actions"].items()}
        direction={mode:decomposition(d,goal) for mode,d in change.items()}
        interaction=decomposition(goal-change["current_both"]-change["future_both"],goal)
        records.append(dict(case=r["case"],lead=r["lead"],task=r["task"],
            errors={arm:float(np.sqrt(np.mean((d-goal)**2))) for arm,d in change.items()},
            direction=direction,time_slot_interaction=interaction,memory_rms_deltas=r["memory_rms_deltas"]))
    table={}
    for lead in p["leads"]:
        cohort=[r for r in records if r["lead"]==lead]
        assert len(cohort)==40
        modes=("ood",*INDICES)
        table[str(lead)]=dict(rms_to_clean={a:regional.paired(cohort,a,"ood") for a in modes},
            future_minus_current=regional.paired(cohort,"future_both","current_both"),
            future_minus_current_wrist=regional.paired(cohort,"future_wrist","current_wrist"),
            median_parallel={a:float(np.median([r["direction"][a]["parallel"] for r in cohort if r["direction"][a] is not None])) for a in modes})
    dst=BASE/"verified.json"; assert not dst.exists()
    write(dst,dict(utc=now(),plan=p["identity_sha256"],sources=sources,measured_pairs=len(rows),
        new_rollouts=0,optimizer_updates=0,summary=table,rows=records))
    print(table,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__);cli.add_argument("stage",choices=("freeze","render","run","audit"))
    cli.add_argument("args",nargs="*");a=cli.parse_args()
    {"freeze":freeze,"render":render,"run":run,"audit":audit}[a.stage](*a.args)
