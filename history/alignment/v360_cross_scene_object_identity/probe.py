"""Check whether clean object identity survives a natural change of scene."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import os
import re

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v201_clean_foreground_support import masks
from v227_clean_metric_geometry.depth import read
from v318_original_grasp_events import labels
from v331_current_spatial_edges import train


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
MASKS = BASE/"object_weights.npz"
VIEWS = ("image","wrist_image")
MIN_AREA = 125


def freeze():
    split_path = ROOT/"dataset_split_v3.json"
    catalog = {r["episode_index"]:r for r in read(split_path)["episodes"]}
    scene = {int(task): re.match(r"^[A-Z_]+_SCENE\d+",Path(r["bddl"]).name).group()
             for task,r in read(labels.PLAN)["tasks"].items()}
    audit_path = masks.BASE/"verified.json"
    source = read(audit_path)
    assert source["original_clean_only"] and source["policy_updates"] == source["new_policy_rollouts"] == 0
    sources = {str(x):sha(x) for x in (Path(__file__), BASE/"GPU.sbatch", BASE/"CPU.sbatch", split_path,
                                    labels.PLAN, audit_path, train.PLAN, Path(train.__file__),
                                    train.DINO/"model.safetensors", train.DINO/"config.json")}
    frames, objects = defaultdict(list), {}
    for f,h in source["sources"].items():
        assert sha(f) == h
        record = read(f)
        assert record["plan"] == source["plan"]
        array = Path(record["coverage"])
        assert sha(array) == record["coverage_sha256"]
        sources.update({f:h,str(array):record["coverage_sha256"]})
        with np.load(array,allow_pickle=False) as saved:
            lookup = saved["coverage"]
        assert lookup.shape == (len(record["rows"]),196) and lookup.dtype == np.uint16
        for row,weight in zip(record["rows"],lookup,strict=True):
            e,fr,view = row["episode"],row["frame"],row["camera"]
            information = catalog[e]
            assert view in VIEWS and row["split"] == information["split"]
            assert record["task"] == information["task_index"] and 0 <= fr < information["length"]
            if row["split"] not in ("train","validation") or row["pixel_area"] < MIN_AREA:
                continue
            if weight.astype(np.float32).sum() < .5 * 65535:
                continue
            key = (e,fr,view,row["object"])
            assert key not in objects
            frames[e,fr,view].append(key)
            objects[key] = (re.sub(r"_\d+$","",row["object"]),weight,row["pixel_area"])
    gallery = defaultdict(list)
    for key,(kind,weight,area) in objects.items():
        gallery[catalog[key[0]]["split"],key[2],kind].append(key)
    feasible = defaultdict(list)
    for (episode,fr,view),nodes in frames.items():
        q = catalog[episode]
        for positive in nodes:
            kind, weight, area = objects[positive]
            donors = gallery[q["split"],view,kind]
            cross = [d for d in donors if scene[catalog[d[0]]["task_index"]] != scene[q["task_index"]]]
            candidates = []
            for negative in nodes:
                other, control, other_area = objects[negative]
                if kind == other or not .5 <= other_area/area <= 2.:
                    continue
                overlap = np.minimum(weight,control).sum()/np.maximum(weight,control).sum()
                if overlap <= .15:
                    candidates.append(negative)
            if not cross or not candidates:
                continue
            feasible[episode,view,kind].append((positive,candidates,cross))
    selected, reused = {}, {}
    weights, sites = [], []

    def index(key):
        if key not in reused:
            e,fr,view,instance = key
            kind,w,area = objects[key]
            reused[key] = len(sites)
            msg = catalog[e]
            weights.append(w)
            sites.append(dict(window=dict(episode_index=e,frame=fr,split=msg["split"],task_index=msg["task_index"]),
                              view=view,instance=instance,kind=kind,area=area,scene=scene[msg["task_index"]]))
        return reused[key]

    for key,options in sorted(feasible.items()):
        positive,others,cross = min(options,key=lambda x:digest(["query_frame_v360",x[0]]))
        negative = min(others,key=lambda k:digest(["within_scene_distractor_v360",positive,k]))
        exemplar = min(cross,key=lambda k:digest(["different_scene_anchor_v360",positive,k]))
        split = catalog[key[0]]["split"]
        selected.setdefault(split,[]).append(dict(anchor=index(exemplar),positive=index(positive),
            negative=index(negative),scene_query=scene[catalog[key[0]]["task_index"]],query_episode=key[0],view=key[1],kind=key[2]))
    assert set(selected)=={"train","validation"}
    assert all(len({r["query_episode"] for r in values})>=20 for values in selected.values())
    fit = {site["window"]["episode_index"] for site in sites if site["window"]["split"]=="train"}
    hold = {site["window"]["episode_index"] for site in sites if site["window"]["split"]=="validation"}
    assert not fit & hold
    base = train.checked()
    assert not MASKS.exists() and not PLAN.exists()
    np.savez_compressed(MASKS,coverage=np.stack(weights))
    sources[str(MASKS)] = sha(MASKS)
    p = dict(utc=now(),source_sha256=sources,original_clean_only=True,trained_new_weights=False,
        no_plus_inputs=True,object_sites=sites,pairs=selected,
        checkpoint=base["checkpoint"],body_plan=base["anchor_plan"],
        object_index_definition="Strip only the trailing simulator instance number",
        sample_rule="One query per original episode, view and asset class; anchor from another scene; "
                    "the other object is in the same query image and within a factor two of area")
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print("DIFFERENT_SCENE_OBJECT_MATCHES",{s:len(v) for s,v in selected.items()},len(sites),flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["source_sha256"].items())
    return p


def run():
    import torch
    from torch.nn import functional as F
    from transformers import Dinov2WithRegistersModel
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v114_dino_spatial_relation.objective import camera_time_groups
    from v124_future_noise_medoid import screen

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    out = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = screen.restore(out/"runtime",screen.checked())
    assert load(p["checkpoint"]["receipt"],rt,read(p["body_plan"]))["step"] == 10000
    fixed = fingerprint(rt.model)
    assert fixed == p["checkpoint"]["fingerprint"] and rt.teacher is None
    rt.model.eval()
    dino,info = Dinov2WithRegistersModel.from_pretrained(str(train.DINO),local_files_only=True,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    dino.eval().requires_grad_(False).cuda()
    identity = torch.eye(768,device="cuda")
    need = defaultdict(list)
    for i,site in enumerate(p["object_sites"]):
        w = site["window"]
        if w["split"] == "validation":
            need[w["episode_index"],w["frame"]].append(i)
    with np.load(MASKS,allow_pickle=False) as source:
        coverage = source["coverage"]
    data = Windows("validation")
    descriptors = {}
    with torch.no_grad():
        for j,ids in enumerate(need.values()):
            item = data.at(p["object_sites"][ids[0]]["window"])
            current = item["current"]
            f,meta = rt.action_conditioning_pass(current, 360000 + j)
            assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external","wrist"]
            visible = camera_time_groups(rt.memories(f,current)[0])[:,0][0]
            teacher = train.teacher_grid(dino,current,identity).reshape(2,196,768)
            for idx in ids:
                site = p["object_sites"][idx]
                v = VIEWS.index(site["view"])
                weights = torch.from_numpy(coverage[idx].astype(np.float32)).cuda()
                weights = weights/weights.sum()
                results = []
                for grid in (visible[v].float(),teacher[v].float()):
                    normalized = F.layer_norm(grid,(grid.shape[-1],))
                    centered = normalized - normalized.mean(0,keepdim=True)
                    results.extend(F.normalize(weights@x,dim=0).cpu().numpy() for x in (normalized,centered))
                descriptors[idx] = results
            if (j+1) % 40 == 0:
                print("REAL_CROSS_SCENE_CLEAN_WINDOWS",j+1,len(need),flush=True)
    assert fixed == fingerprint(rt.model)
    samples = []
    for row in p["pairs"]["validation"]:
        a,b,c = [descriptors[row[k]] for k in ("anchor","positive","negative")]
        size = [p["object_sites"][row[k]]["area"] for k in ("anchor","positive","negative")]
        scores = [float(a_ @ (b_-c_)) for a_,b_,c_ in zip(a,b,c,strict=True)]
        scores.append(abs(float(np.log(size[0]/size[2])))-abs(float(np.log(size[0]/size[1]))))
        samples.append(dict(pair=row,margins=scores))
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],node=node["NodeList"],samples=samples,
        frozen_original_policy=True,policy_updates=0,plus_inputs=0,new_rollouts=0,original_clean_only=True))


def audit(job):
    slurm_done(job)
    p, src = checked(),BASE/f"GPU_{job}/completed.json"
    r = read(src)
    assert r["plan"] == p["identity_sha256"] and r["policy_updates"] == r["plus_inputs"] == r["new_rollouts"] == 0
    assert [x["pair"] for x in r["samples"]] == p["pairs"]["validation"]
    names = ("native_raw","native_centered","dinov2_raw","dinov2_centered","area_only")
    summary = {}
    for view in VIEWS:
        by_episode = defaultdict(list)
        for row in r["samples"]:
            spec = row["pair"]
            if spec["view"] != view:
                continue
            a,b,c = [p["object_sites"][spec[k]] for k in ("anchor","positive","negative")]
            assert b["window"] == c["window"] and a["scene"] != b["scene"] and a["kind"] == b["kind"] != c["kind"]
            vals = np.array(row["margins"])
            assert vals.shape == (5,) and np.isfinite(vals).all()
            by_episode[spec["query_episode"]].append((vals>0)+.5*(vals==0))
        group = np.stack([np.mean(x,axis=0) for x in by_episode.values()])
        draws = np.random.default_rng(360).integers(len(group),size=(10000,len(group)))
        differences = group[:,[2,3]]-group[:,[0,1]]
        summary[view] = dict(episodes=len(group), comparisons=sum(map(len,by_episode.values())),
            episode_accuracy=dict(zip(names,group.mean(0).tolist(),strict=True)),
            paired_delta_teacher_vs_native_95=np.quantile(differences[draws].mean(1),[.025,.975],axis=0).tolist())
    sink = BASE/"verified.json"
    assert not sink.exists()
    write(sink,dict(utc=now(),plan=p["identity_sha256"],source_sha256=sha(src),metrics=summary,
                   clean_data_only=True,scope="No fitted diagnostic; masks identify objects for scoring only"))
    print(summary,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run","audit"))
    parser.add_argument("args",nargs="*")
    a = parser.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[a.stage](*a.args)
