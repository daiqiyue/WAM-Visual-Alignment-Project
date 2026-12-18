"""Calibrate a frozen donor's current wrist memory using paired clean demonstrations."""

from argparse import ArgumentParser
from pathlib import Path
import os

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v326_native_wrist_checkpoint_mix import mix


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
SPLIT = ROOT / "dataset_split_v3.json"
ALPHAS = (0.10, 0.20, 0.35, 0.50)
RANK = 128
LIMIT = 1.03


def freeze():
    src = mix.checked()
    uncalibrated = mix.BASE / "verified.json"
    proof = read(uncalibrated)
    assert proof["plan"] == src["identity_sha256"] and proof["selected"] is None
    all_demos = read(SPLIT)["episodes"]
    train = sorted((e for e in all_demos if e["split"] == "train"), key=lambda e: (e["task_index"], e["episode_index"]))
    held = {e["episode_index"] for e in all_demos if e["split"] == "validation"}
    assert len(train) == 308 and len(held) == 71 and not {e["episode_index"] for e in train} & held
    windows = []
    for n, e in enumerate(train):
        ep, task = e["episode_index"], e["task_index"]
        region = n % 3
        lo, hi = e["length"] * region // 3, e["length"] * (region+1) // 3
        frame = lo + int(digest(["wrist_calibration", ep])[:16], 16) % (hi-lo)
        windows.append(dict(episode_index=ep,task_index=task,frame=frame,split="train"))
    paths = (Path(__file__), BASE/"GPU.sbatch", BASE/"CPU.sbatch", SPLIT, mix.PLAN,
             Path(mix.__file__), uncalibrated, BASE.parent/"v325_temporal_background_causality/verified.json")
    plan = dict(utc=now(), source=src["identity_sha256"], fit_windows=windows,
                validation=src["validation"], training_episodes=len(train), validation_episodes=len(held),
                only_original_clean=True, actual_reader_layers=8, slot="current_wrist", rank=RANK,
                alphas=ALPHAS, clean_mae_limit=LIMIT,
                fit="centred rank-128 orthogonal Procrustes in leading directions of paired donor-anchor differences",
                selection="largest aligned donor fraction passing whole/prefix clean MAE and lowering held-out wrist mismatch; raw uses same fractions as a control",
                optimizer_updates=0, no_plus_reads=True,
                sources={str(f):sha(f) for f in paths})
    plan["identity_sha256"] = digest(plan)
    assert not PLAN.exists(); write(PLAN,plan)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def selected(model_output, ix):
    import torch

    return torch.cat([z.index_select(1,ix) for z in model_output],dim=0).float()


def read_both(blend,current,seed):
    assert blend.mode == "anchor"
    a=mix.native.memory(blend.rt,current,seed)
    blend.set("donor")
    try:
        d=mix.native.memory(blend.rt,current,seed)
    finally:
        blend.set("anchor")
    return a,d


def solve(cross, diff_cov, donor_mean, anchor_mean, rank):
    import torch

    eigen, axes = torch.linalg.eigh((diff_cov+diff_cov.mT)*.5)
    q=axes[:,:, -rank:]
    u, _, vh=torch.linalg.svd(q.mT@cross@q,full_matrices=False)
    r=u@vh
    identity=torch.eye(rank,device=q.device,dtype=q.dtype).expand_as(r)
    torch.testing.assert_close(q.mT@q,identity,rtol=0,atol=1e-4)
    torch.testing.assert_close(r@r.mT,identity,rtol=0,atol=1e-4)
    assert torch.isfinite(r).all()
    return dict(basis=q, rotation=r, donor_mean=donor_mean, anchor_mean=anchor_mean,
                explained_difference=((eigen[:,-rank:].clamp(min=0).sum(-1))/eigen.clamp(min=0).sum(-1)).tolist())


def align(value,fit):
    q,r=fit["basis"],fit["rotation"]
    centred=value-fit["donor_mean"][:,None,:]
    projected=centred@q
    return centred+(projected@r-projected)@q.mT+fit["anchor_mean"][:,None,:]


def replace(original,values,ix):
    return [v.clone().index_copy_(1,ix,y[None].to(v.dtype)) for v,y in zip(original,values,strict=True)]


def fit_policy(blend,plan,ix):
    import torch
    from v6.data import Windows
    from wrappers.models import CurrentObservation

    train=Windows("train")
    corpus={e["episode_index"]:e for e in train.episodes}
    assert set(corpus)=={r["episode_index"] for r in plan["fit_windows"]}
    n=0; trained=set(); dsum=torch.zeros(8,2048,device="cuda"); asum=torch.zeros_like(dsum)
    cross=torch.zeros(8,2048,2048,device="cuda"); dev=torch.zeros_like(cross)
    for spec in plan["fit_windows"]:
        ep,t=spec["episode_index"],spec["frame"]
        assert ep not in trained and corpus[ep]["task_index"]==spec["task_index"] and corpus[ep]["split"]=="train"
        table,rgb=train.episode(ep)
        current=CurrentObservation(rgb["image"][t].copy(),rgb["wrist_image"][t].copy(),
            np.asarray(table.iloc[t]["observation.state"],dtype=np.float32).copy(),corpus[ep]["instruction"])
        rows=np.arange(196).reshape(14,14)[ep%2::2,(ep//2)%2::2].ravel()
        ith=ix[torch.as_tensor(rows,device=ix.device)]
        ref,donor=read_both(blend,current,327000+ep)
        a,d=selected(ref,ith),selected(donor,ith)
        dsum+=d.sum(1);asum+=a.sum(1);cross.baddbmm_(d.mT,a)
        gap=d-a;dev.baddbmm_(gap.mT,gap)
        n+=len(rows);trained.add(ep)
        if len(trained)%25==0:
            print("CLEAN_CALIBRATION_EPISODES",len(trained),n,flush=True)
    assert len(trained)==308 and n==308*49
    dm,am=dsum/n,asum/n
    delta=dm-am
    fit=solve(cross-n*(dm[:,:,None]*am[:,None,:]),dev-n*(delta[:,:,None]*delta[:,None,:]),dm,am,RANK)
    del train
    return fit,sorted(trained),n


def summarize(rows):
    base=np.mean([r["loss"]["anchor"] for r in rows],axis=0)
    feature=np.mean([r["mismatch"] for r in rows],axis=0)
    scores={}
    for name in rows[0]["loss"]:
        result=np.mean([r["loss"][name] for r in rows],axis=0)
        assert np.isfinite(result).all()
        ratio=result/base
        scores[name]=dict(mae=result.tolist(), ratio=ratio.tolist(),
            changed=sum(r["changed"][name] for r in rows), passes_clean=bool((ratio<=LIMIT).all()))
    eligible=[f"aligned_{a:.2f}" for a in ALPHAS if scores[f"aligned_{a:.2f}"]["passes_clean"]
              and scores[f"aligned_{a:.2f}"]["changed"]==len(rows) and feature[1]<feature[0]]
    return dict(scores=scores, mean_mismatch_raw_aligned=feature.tolist(), selected=eligible[-1] if eligible else None)


def run():
    import torch
    from v6.data import Windows
    from v124_future_noise_medoid import screen
    from v124_future_noise_medoid.consensus import normalized_actions
    from v259_gallery_attention import probe
    from wrappers.models import CurrentObservation

    allocation(); assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked(); source=mix.checked(); assert p["source"]==source["identity_sha256"]
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}";out.mkdir()
    rt=mix.native.restored(out,{"checkpoint":source["native"]["receipt"]["sha256"]},source["native"],probe.checked())
    rows=[]
    with torch.no_grad():
        blend=mix.PairedMemory(rt,source)
        for mode,saved in source["fixture"].items():
            assert sha(saved["obs"])==saved["obs_sha256"] and sha(saved["actions"])==saved["action_sha256"]
            with np.load(saved["obs"],allow_pickle=False) as a:
                ob=CurrentObservation(a["image"],a["wrist_image"],a["proprio"],str(a["instruction"].item()))
            old=np.load(saved["actions"],allow_pickle=False)[:8].copy();old[:,6]=old[:,6]<0
            np.testing.assert_array_equal(blend.replay(ob,saved["seed"],mode),old)
        ix=torch.as_tensor(mix.WRIST["current_wrist"].copy(),device="cuda")
        fit,train_ids,n=fit_policy(blend,p,ix)
        val=Windows("validation")
        assert not {e["episode_index"] for e in val.episodes}&set(train_ids)
        for index in p["validation"]:
            x=val.get(index); current=x["current"]; seed=900+index
            assert x["split"]=="validation"
            ref,donor=read_both(blend,current,seed)
            a,d=selected(ref,ix),selected(donor,ix)
            z=align(d,fit)
            base=mix.native.action(rt,current,seed,ref)
            results={"anchor":base}
            for key,target in (("raw",d),("aligned",z)):
                for value in ALPHAS:
                    altered=replace(ref,torch.lerp(a,target,value),ix)
                    results[f"{key}_{value:.2f}"]=mix.native.action(rt,current,seed,altered)
            loss={k:screen.losses(normalized_actions(y,rt.adapter.stats),x["actions"],x["action_mask"]) for k,y in results.items()}
            mismatch=[float((i-a).square().mean().sqrt()) for i in (d,z)]
            rows.append(dict(index=index,episode=x["episode_index"],loss=loss,mismatch=mismatch,
                changed={k:bool(np.any(y!=base)) for k,y in results.items()}))
            if len(rows)%20==0:
                print("CLEAN_CALIBRATION_VALIDATION",len(rows),flush=True)
        assert blend.mode=="anchor" and blend.fingerprint(rt.model)==blend.native_digest
    summary=summarize(rows)
    artifact=None
    if summary["selected"] is not None:
        # Run evidence stays private until an independently checked shared admission.
        coefficients=out/"calibration.npz"
        np.savez_compressed(coefficients,**{k:v.detach().cpu().numpy() for k,v in fit.items() if k!="explained_difference"})
        artifact=dict(path=str(coefficients),sha256=sha(coefficients),bytes=coefficients.stat().st_size)
    write(out/"completed.json",dict(plan=p["identity_sha256"],rows=rows,train_episodes=train_ids,
        sampled_pairs_per_reader=n,explained_difference=fit["explained_difference"],summary=summary,artifact=artifact,
        optimizer_updates=0, no_plus_read=True, originals_exact=True))


def audit(job):
    slurm_done(job); p=checked(); source=BASE/f"GPU_{job}/completed.json"
    raw=read(source);rows=raw["rows"]
    assert raw["plan"]==p["identity_sha256"] and raw["no_plus_read"] and raw["originals_exact"]
    assert raw["optimizer_updates"]==0 and raw["sampled_pairs_per_reader"]==308*49
    assert raw["train_episodes"]==sorted(r["episode_index"] for r in p["fit_windows"])
    assert [r["index"] for r in rows]==p["validation"] and len({r["episode"] for r in rows})==71
    assert not set(raw["train_episodes"])&{r["episode"] for r in rows}
    result=summarize(rows); assert result==raw["summary"]
    if result["selected"] is not None:
        assert sha(raw["artifact"]["path"])==raw["artifact"]["sha256"]
    out=BASE/"verified.json"; assert not out.exists()
    write(out,dict(utc=now(),plan=p["identity_sha256"], source_sha256=sha(source), artifact=raw["artifact"],
        clean_fit_episodes=308, clean_validation_episodes=71, no_plus_read=True, optimizer_updates=0, **result))
    print(result,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__);parser.add_argument("stage",choices=("freeze","run","audit"));parser.add_argument("arg",nargs="*")
    a=parser.parse_args();{"freeze":freeze,"run":run,"audit":audit}[a.stage](*a.arg)
