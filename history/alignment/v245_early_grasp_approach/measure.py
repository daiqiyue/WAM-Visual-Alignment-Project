"""Read earlier approach displacement toward a verified physical grasp on clean data."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from v33.common import digest, now, sha, write
from v213_bilateral_contact_readout import probe
from v227_clean_metric_geometry.depth import read
from v227_clean_metric_geometry.recovery.depth_readout import coefficient
from v237_grip_relative_surface import prepare as surface
from v239_object_surface_correspondence import prepare as tracked
from v242_grip_surface_orientation import screen


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
LEAD_BAND = (24,72)
REFERENCE_LEAD = 40


def freeze():
    assert not PLAN.exists()
    contacts = probe.checked()
    verified = surface.BASE/"verified_readout.json"
    proof = read(verified)
    assert proof["original_clean_only"] and not proof["new_policy_updates"]
    assert all(sha(path)==h for path,h in proof["sources"].items())
    baseline = read(surface.PLAN)
    assert contacts["checkpoint"]["receipt"]["sha256"] == baseline["point"]
    links = (Path(__file__),BASE/"MEASURE_CPU.sbatch",probe.PLAN,verified,surface.PLAN,
             Path(tracked.__file__),Path(screen.__file__))
    p = dict(utc=now(), original_clean_only=True, prior_native_checkpoint=baseline["point"],
             frame_selection="verified first physical grasp per episode, within 24 to 72 steps; nearest to fixed 40",
             lead_band=LEAD_BAND, reference_lead=REFERENCE_LEAD, early_far_reference_m=.06,
             estimand="3D displacement from current tool to earliest verified successful bilateral contact, expressed in current tool frame",
             shared_geometry_control="current task, raw state and verified object grid location; metric surface positive control only",
             sources={**proof["sources"],**{str(path):sha(path) for path in links}})
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print("early contact plan locked",p["identity_sha256"],flush=True)


def join(split, contact, baseline, tracked_frames, meta, cases, sources, feature_path):
    with np.load(feature_path,allow_pickle=False) as data:
        arrays = {k:data[k] for k in data.files}
    flat = [(r["window"],t) for r in baseline["rows"][split] for t in r["tiles"]]
    indexed = screen.build(flat,arrays)
    kept_by_object = defaultdict(list)
    for (ep, object_name),frames in tracked_frames.items():
        if meta[ep]["split"] != split:
            continue
        for frame,(positions,tiles) in frames.items():
            indices = [indexed[ep,frame,int(tile)][0] for tile in tiles if (ep,frame,int(tile)) in indexed]
            if indices:
                for tile in tiles:
                    key = ep,frame,int(tile)
                    if key in indexed:
                        np.testing.assert_allclose(indexed[key][1],positions[tile],rtol=0,atol=1e-9)
                kept_by_object[ep,object_name].append((frame,indices))
    earliest = {}
    for row in sorted(contact["records"][split],key=lambda r:(r["event"],r["object"])):
        assert row["split"] == split and row["transport_metres"] >= .02
        earliest.setdefault(row["episode"],row)
    observations = []
    for ep,row in sorted(earliest.items()):
        event = row["event"]
        candidates = [(frame,ids) for frame,ids in kept_by_object[ep,row["object"]]
                      if LEAD_BAND[0] <= event-frame <= LEAD_BAND[1]]
        if not candidates:
            continue
        frame,ids = min(candidates,key=lambda entry:(abs(event-entry[0]-REFERENCE_LEAD),entry[0]))
        pose, registered = tracked.read_states(ep,cases,meta,sources)
        assert row["object"] in registered[frame]
        current,future = pose[[frame,event]]
        delta = Rotation.from_rotvec(current[3:6]).inv().apply(future[:3]-current[:3])
        a = arrays["geometry"][ids].mean(0)
        np.testing.assert_allclose(a[-8:],current,rtol=0,atol=1e-7)
        observations.append(dict(episode=ep,task=row["task"],frame=frame,event=event,delta=delta,
                                 geometry=np.r_[a,frame/meta[ep]["length"]],
                                 visual=arrays["visual"][ids].mean(0),shifted=arrays["shifted"][ids].mean(0),
                                 surface=arrays["targets"][ids].mean(0)))
    return observations,len(earliest)


def design(rows):
    g = np.asarray([r["geometry"] for r in rows])
    baseline = np.c_[g[:,:10],g[:,-9:]]
    return dict(proprio_task=baseline,geometry=g,
                geometry_visual=np.c_[g,[r["visual"] for r in rows]],
                geometry_shifted=np.c_[g,[r["shifted"] for r in rows]],
                geometry_plus_verified_surface=np.c_[g,[r["surface"] for r in rows]])


def metrics(train,test):
    target = np.asarray([r["delta"] for r in train])
    truth = np.asarray([r["delta"] for r in test])
    estimates = {name:np.stack([coefficient(x,y,np.ones(len(target))) for y in target.T],axis=1)
                 for name,x in design(train).items()}
    errors = {name:1000*np.linalg.norm(x@estimates[name]-truth,axis=1) for name,x in design(test).items()}
    errors["hold_current"] = 1000*np.linalg.norm(truth,axis=1)
    keep = (np.linalg.norm(truth,axis=1) >= .06)
    draws = np.random.default_rng(245).integers(0,len(test),(10000,len(test)))
    diffs = {}
    for name,e in errors.items():
        delta = errors["geometry_visual"]-e
        diffs[name] = np.quantile(delta[draws].mean(1),[.025,.975]).tolist()
    return dict(mean_3d_error_mm={name:float(e.mean()) for name,e in errors.items()},paired_visual_minus_95_mm=diffs,
                far_at_least_60mm=dict(episodes=int(keep.sum()),mean_error_mm=
                {name:float(e[keep].mean()) for name,e in errors.items()} if keep.any() else {}))


def run():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["original_clean_only"] and all(sha(path)==h for path,h in p["sources"].items())
    meta,cases,_,tracks,sources = tracked.support()
    contact,base = map(read,(probe.PLAN,surface.PLAN))
    readout = read(surface.BASE/"verified_readout.json")
    feature = {Path(path).stem:Path(path) for path in readout["sources"] if Path(path).suffix==".npz"}
    sets, covered = {}, {}
    for split in screen.SPLITS:
        rows,eligible = join(split,contact,base,tracks,meta,cases,sources,feature[split])
        sets[split] = rows
        covered[split] = dict(original_verified_grasp_episodes=eligible,early_feature_matched=len(rows),
                              tasks=sorted({r["task"] for r in rows}),
                              actual_lead_steps=[r["event"]-r["frame"] for r in rows])
    train,test = [sets[split] for split in screen.SPLITS]
    assert not {r["episode"] for r in train}&{r["episode"] for r in test}
    result = metrics(train,test) if len(train)>=20 and len(test)>=10 else None
    file = BASE/"verified.json"
    assert not file.exists()
    write(file,dict(utc=now(),status="completed",plan=p["identity_sha256"],original_clean_only=True,coverage=covered,
                    metrics=result,early_held_rows=[{k:r[k] for k in ("episode","task","frame","event")} for r in test],
                    verified_sources=sources,policy_updates=0,new_rollouts=0,shared_writes=0))
    print({k:(v["original_verified_grasp_episodes"],v["early_feature_matched"],v["tasks"])
           for k,v in covered.items()},result,flush=True)


if __name__ == "__main__":
    import sys
    freeze() if sys.argv[1:] == ["--freeze"] else run()
