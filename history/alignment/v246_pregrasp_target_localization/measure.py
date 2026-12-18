"""Locate the first physically verified target before grasp, with no location given to the predictor."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID, ridge, predict, visual_design, weight_by_episode
from v201_clean_foreground_support import masks
from v213_bilateral_contact_readout import probe as contact
from v227_clean_metric_geometry.depth import read


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
SPLITS = ("train","validation")
CAMERAS = ("image","wrist_image")
BANDS = ((16,31),(32,55),(56,80))
METHODS = ("proprio_task","with_visual","misplaced_visual")


def compact(grid):
    grid = grid.astype(float)/65535.
    peak = float(grid.max())
    if peak < .10:
        return None
    return dict(center=((grid/grid.sum()) @ GRID).tolist(),
                support=np.flatnonzero(grid >= max(.05,peak*.3)).tolist())


def freeze():
    assert not PLAN.exists()
    lab = contact.checked()
    proof_file = masks.BASE/"verified.json"
    confirmed = read(proof_file)
    assert confirmed["original_clean_only"] and confirmed["plan"] == masks.checked()["identity_sha256"]
    target = {}
    for split in SPLITS:
        for event in sorted(lab["records"][split],key=lambda r:(r["event"],r["object"])):
            assert event["split"] == split and event["transport_metres"] >= .02
            target.setdefault(event["episode"],event)
    signed = [Path(__file__),BASE/"EXTRACT_GPU.sbatch",BASE/"AUDIT_CPU.sbatch",contact.PLAN,proof_file]
    sources = {str(path):sha(path) for path in signed}
    screens = defaultdict(dict)
    for path,checksum in confirmed["sources"].items():
        assert sha(path) == checksum
        result = read(path)
        assert result["plan"] == confirmed["plan"] and sha(result["coverage"]) == result["coverage_sha256"]
        sources.update({path:checksum,result["coverage"]:result["coverage_sha256"]})
        with np.load(result["coverage"],allow_pickle=False) as data:
            grids = data["coverage"]
        for row,grid in zip(result["rows"],grids,strict=True):
            ep, frame = row["episode"],row["frame"]
            point = target.get(ep)
            if point is None or not 16 <= point["event"]-frame <= 80:
                continue
            assert row["split"] == point["split"] and result["task"] == point["task"]
            value = compact(grid)
            if value is not None:
                screens[ep,frame,row["camera"]][row["object"]] = value
    records = {split:[] for split in SPLITS}
    for ep,point in sorted(target.items()):
        name = point["object"]
        for lo,hi in BANDS:
            frames = range(max(0,point["event"]-hi),point["event"]-lo+1)
            candidates = []
            for frame in frames:
                views = {}
                for camera in CAMERAS:
                    objects = screens.get((ep,frame,camera),{})
                    if name in objects:
                        views[camera] = dict(target=objects[name],other={o:v for o,v in objects.items() if o!=name})
                if len(views):
                    candidates.append((frame,views))
            if candidates:
                # Prefer the predeclared lead-band centre, regardless of policy or view performance.
                frame,views = min(candidates,key=lambda item:(abs(2*(point["event"]-item[0])-lo-hi), item[0]))
                window = dict(episode_index=ep,frame=frame,task_index=point["task"],split=point["split"])
                records[point["split"]].append(dict(window=window,object=name,lead_band=[lo,hi],
                                                     contact_step=point["event"],views=views))
    coverage = {}
    for split,rows in records.items():
        coverage[split] = {view:dict(windows=len(selected),episodes=len({r["window"]["episode_index"] for r in selected}),
                                    tasks=sorted({r["window"]["task_index"] for r in selected}),
                                    other_object_windows=sum(bool(r["views"][view]["other"]) for r in selected))
                           for view in CAMERAS if (selected := [r for r in rows if view in r["views"]])}
    assert not {r["window"]["episode_index"] for r in records["train"]}&{r["window"]["episode_index"] for r in records["validation"]}
    p = dict(utc=now(), original_clean_only=True, checkpoint=lab["checkpoint"], checkpoint_plan=lab["checkpoint_plan"],
             original_pixels=True, target_semantics="first verified bilateral contact followed by transport",
             future_position_in_predictor=False, future_contact_step_in_predictor=False,
             true_masks_given_to_predictor=False, coverage=coverage, rows=records, sources=sources)
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print(coverage,p["identity_sha256"],flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["original_clean_only"] and all(sha(path)==h for path,h in p["sources"].items())
    return p


def extract():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader
    from v204_local_foreground_alignment.extract import grids

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    job = os.environ["SLURM_JOB_ID"]
    out = BASE/f"GPU_{job}"
    out.mkdir()
    runtime = screen.restore(out/"runtime",screen.checked())
    point = p["checkpoint"]
    assert load(point["receipt"],runtime,read(p["checkpoint_plan"]))["step"] == 10000
    assert fingerprint(runtime.model)==point["fingerprint"] and runtime.teacher is None
    runtime.model.eval().requires_grad_(False)
    proj = torch.randn(2048,64,generator=torch.Generator().manual_seed(24601)).cuda()/8
    files = {}
    for split in SPLITS:
        data = Windows(split)
        features,states = [],[]
        with torch.no_grad():
            for i,row in enumerate(p["rows"][split]):
                w = row["window"]
                item = data.at(w)
                assert item["split"] == split
                current = item["current"]
                seed = 246000 + 2000*w["episode_index"] + w["frame"]
                hidden,meta = runtime.action_conditioning_pass(current,seed)
                assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external","wrist"]
                memory = runtime.memories(hidden,current)[0]
                if i == 0:
                    assert_reader(runtime,item,seed,memory)
                features.append(grids(memory,proj).cpu().numpy().astype(np.float16))
                states.append(np.r_[np.eye(10)[w["task_index"]],current.proprio,w["frame"]/520])
                if (i+1)%50 == 0:
                    print("PREGRASP_CLEAN_FEATURES",split,i+1,flush=True)
        path=out/f"{split}.npz"
        np.savez_compressed(path,features=features,states=states)
        files[str(path)] = sha(path)
    assert fingerprint(runtime.model)==point["fingerprint"]
    write(out/"completed.json",dict(utc=now(),job=job,node=node["NodeList"],plan=p["identity_sha256"],
          sources=files,unchanged_native_checkpoint=True,teacher_or_target_in_policy=False,
          new_policy_updates=0,scored_rollouts=0,shared_bytes_written=0))


def scope(errors,rows,selected):
    groups=defaultdict(list)
    for i in np.flatnonzero(selected):
        groups[rows[i]["window"]["episode_index"]].append(i)
    if not groups:
        return dict(windows=0,episodes=0)
    v={name:np.array([arr[ids].mean() for ids in groups.values()]) for name,arr in errors.items()}
    draws=np.random.default_rng(246).integers(0,len(groups),(10000,len(groups)))
    return dict(windows=int(selected.sum()),episodes=len(groups),mean={k:float(x.mean()) for k,x in v.items()},
                visual_minus95={k:np.quantile((v["with_visual"]-v[k])[draws].mean(1),[.025,.975]).tolist()
                                for k in ("proprio_task","misplaced_visual")})


def fit_view(view,train,val,archive):
    k=CAMERAS.index(view)
    ti = [i for i,r in enumerate(train) if view in r["views"]]
    vi = [i for i,r in enumerate(val) if view in r["views"]]
    x,g = (archive["train"][name][ti] for name in ("states","features"))
    xv,gv = (archive["validation"][name][vi] for name in ("states","features"))
    selected=[val[i] for i in vi]
    point=np.array([train[i]["views"][view]["target"]["center"] for i in ti])
    distance=np.square(point[:,None]-GRID).sum(-1)
    y=np.exp(-distance/(2*(.65/14)**2))
    ep=np.array([train[i]["window"]["episode_index"] for i in ti])
    assert len(set(ep)) >= 15
    weights=weight_by_episode(ep)
    prior=predict(xv,ridge(x,y,weights,.1))
    fold=np.searchsorted(np.unique(ep),ep)%5
    oof=np.empty_like(y)
    for j in range(5):
        same=fold==j
        oof[same]=predict(x[same],ridge(x[~same],y[~same],weights[~same],.1))
    dims=list(g.shape)
    local=visual_design(g[:,k].astype(np.float32))
    vlocal=visual_design(gv[:,k].astype(np.float32))
    model=ridge(local.reshape(len(ti)*196,-1),(y-oof).reshape(-1,1),np.repeat(weights,196),.25)
    fix=predict(vlocal.reshape(len(vi)*196,-1),model).reshape(len(vi),196)
    moved=np.roll(fix.reshape(len(vi),14,14),(5,7),axis=(1,2)).reshape(len(vi),196)
    scores=dict(zip(METHODS,(prior,prior+fix,prior+moved),strict=True))
    expected=np.array([r["views"][view]["target"]["center"] for r in selected])
    errors={key:256*np.linalg.norm(GRID[a.argmax(axis=1)]-expected,axis=1) for key,a in scores.items()}
    controls=[]
    for row in selected:
        targets=row["views"][view]
        target=set(targets["target"]["support"])
        foil={tile for other in targets["other"].values() for tile in other["support"]}
        # Only score a target versus a distinct region on the original image grid.
        controls.append((sorted(target-foil),sorted(foil-target)))
    has_foil=np.array([bool(target and foil) for target,foil in controls])
    rank={}
    for key,score in scores.items():
        row_hits=np.zeros(len(selected))
        for i,(target,foil) in enumerate(controls):
            if has_foil[i]:
                row_hits[i]=max(score[i,target]) > max(score[i,foil])
        rank[key]=row_hits
    return dict(localization_px=scope(errors,selected,np.ones(len(selected),dtype=bool)),
                near_16_to_31_px=scope(errors,selected,np.array([r["lead_band"]==[16,31] for r in selected])),
                earlier_56_to_80_px=scope(errors,selected,np.array([r["lead_band"]==[56,80] for r in selected])),
                real_other_object_rank=scope(rank,selected,has_foil), feature_shape=dims)


def audit(gpu):
    p=checked()
    slurm_done(gpu)
    path=BASE/f"GPU_{gpu}/completed.json"
    receipt=read(path)
    assert receipt["plan"]==p["identity_sha256"] and receipt["unchanged_native_checkpoint"]
    archive={}
    for split in SPLITS:
        file=path.with_name(f"{split}.npz")
        assert sha(file)==receipt["sources"][str(file)]
        with np.load(file,allow_pickle=False) as data:
            archive[split]={k:data[k] for k in ("features","states")}
        assert archive[split]["features"].shape==(len(p["rows"][split]),2,196,64)
    measures={view:fit_view(view,p["rows"]["train"],p["rows"]["validation"],archive) for view in CAMERAS}
    output=BASE/"verified.json"
    assert not output.exists()
    write(output,dict(utc=now(),status="completed",plan=p["identity_sha256"],original_clean_only=True,
                      results=measures,source_sha256=sha(path),new_policy_updates=0,new_rollouts=0))
    print(measures,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","extract","audit"))
    cli.add_argument("gpu",nargs="?")
    args=cli.parse_args()
    if args.stage=="freeze":
        freeze()
    elif args.stage=="extract":
        extract()
    else:
        audit(args.gpu)
