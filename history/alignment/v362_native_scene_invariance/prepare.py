"""Lock paired natural scene supervision and cache frozen native references."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import train
from v360_cross_scene_object_identity import probe as gallery


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
ARMS = ("cross_scene","same_scene")
VIEW = "wrist_image"


def freeze():
    slurm_done("7235582")
    source, common = gallery.checked(), train.checked()
    prior = gallery.BASE/"verified.json"
    assert read(prior)["plan"] == source["identity_sha256"] and source["no_plus_inputs"]
    assert source["checkpoint"] == common["checkpoint"]
    sites = source["object_sites"]
    same_scene = defaultdict(list)
    for i,r in enumerate(sites):
        if r["view"] == VIEW and r["window"]["split"] == "train":
            same_scene[r["scene"],r["kind"]].append(i)
    train_pairs = []
    for r in source["pairs"]["train"]:
        if r["view"] != VIEW:
            continue
        positive,negative,cross = (sites[r[k]] for k in ("positive","negative","anchor"))
        assert positive["kind"] == cross["kind"] != negative["kind"]
        assert positive["scene"] != cross["scene"] and positive["window"] == negative["window"]
        eligible = [i for i in same_scene[positive["scene"],r["kind"]]
                    if sites[i]["window"]["episode_index"] != r["query_episode"]]
        if not eligible:
            continue
        close = min(eligible,key=lambda i: (abs(np.log(sites[i]["area"]/cross["area"])),
                   digest(["matched_same_scene",r["positive"],i])))
        train_pairs.append(dict(positive=r["positive"],negative=r["negative"],cross_scene=r["anchor"],
                                same_scene=close,kind=r["kind"],episode=r["query_episode"]))
    assert len(train_pairs) >= 120 and len({r["kind"] for r in train_pairs}) == 4
    assert len({r["episode"] for r in train_pairs}) >= 90
    ordinal = sorted(range(len(train_pairs)),key=lambda i:digest(["pair_order",train_pairs[i]]))
    stream = {}
    for j,entry in enumerate(common["schedule"]):
        if j % 4 == 3:
            stream[str(entry["index"])] = ordinal[(j//4)%len(ordinal)]
    assert len(stream)==1250 and len(set(stream.values()))==len(train_pairs)
    validation = [r for r in source["pairs"]["validation"] if r["view"]==VIEW]
    assert len(validation)==37
    paths = [Path(__file__),BASE/"GPU.sbatch",BASE/"CPU.sbatch",gallery.PLAN,gallery.MASKS,prior,train.PLAN,
             Path(gallery.__file__),BASE/"experiment.py"]
    p = dict(utc=now(),original_clean_only=True,policy_updates=0,teacher="frozen native first action reader",
             paired_arms=ARMS,site_source=source["identity_sha256"],schedule_plan=common["identity_sha256"],
             training_pairs=train_pairs,auxiliary_steps=stream,held_cross_scene=validation,
             similarity_temperature=.20,auxiliary_weight=.015,auxiliary_video_lora_fraction=.15,
             teacher_outside_execution=True,training_teacher_never_uses_validation=True,shared_writes=0,
             sources={str(f):sha(f) for f in paths})
    p["identity_sha256"] = digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    print("LOCKED_NATURAL_SUPERVISION",len(train_pairs),len({r["episode"] for r in train_pairs}),len(stream),flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def pooled(memory, mask):
    import torch
    from torch.nn import functional as F
    from v114_dino_spatial_relation.objective import camera_time_groups

    raw = camera_time_groups(memory)[:,0,1].float()
    assert tuple(raw.shape)==(1,196,2048) and mask.shape[-1]==196 and mask.ndim==2
    values = F.layer_norm(raw[0],(2048,))
    values = values-values.mean(0,keepdim=True)
    mass = mask.float().sum(dim=1,keepdim=True)
    assert bool((mass>0).all())
    return F.normalize((mask.float()/mass)@values,dim=1)


def extract():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p,common = checked(),train.checked()
    assert p["schedule_plan"] == common["identity_sha256"]
    src = gallery.checked()
    assert p["site_source"] == src["identity_sha256"]
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}_references"
    out.mkdir()
    rt=screen.restore(out/"runtime",screen.checked())
    point=common["checkpoint"]
    assert load(point["receipt"],rt,read(common["anchor_plan"]))["step"]==10000
    fixed=fingerprint(rt.model)
    assert fixed==point["fingerprint"] and rt.teacher is None
    rt.model.eval()
    with np.load(gallery.MASKS,allow_pickle=False) as f:
        weights=f["coverage"]
    train_ids=sorted({row[k] for row in p["training_pairs"] for k in ARMS})
    validation_ids=sorted({row["anchor"] for row in p["held_cross_scene"]})
    assert not set(train_ids)&set(validation_ids)
    rows = {}
    with torch.no_grad():
        for split,ids in (("train",train_ids),("validation",validation_ids)):
            data=Windows(split)
            vectors=[]
            for idx in ids:
                r=src["object_sites"][idx]
                assert r["view"]==VIEW and r["window"]["split"]==split
                item=data.at(r["window"])
                f,meta=rt.action_conditioning_pass(item["current"],362000+idx)
                assert not meta["GT_future_in_condition"] and meta["camera_order"]==["external","wrist"]
                m=rt.memories(f,item["current"])[0]
                vector=pooled(m,torch.as_tensor(weights[idx:idx+1].astype(np.float32),device="cuda"))
                vectors.append(vector.cpu().numpy()[0])
            destination=out/f"{split}.npz"
            np.savez_compressed(destination, ids=np.asarray(ids), vectors=np.stack(vectors))
            rows[split]=dict(path=str(destination),sha256=sha(destination),sites=len(ids))
            print("REAL_FROZEN_NATIVE_ANCHORS",split,len(ids),flush=True)
    assert fixed==fingerprint(rt.model)
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],node=node["NodeList"],
                                   artifacts=rows,source_checkpoint=point["receipt"]["sha256"],
                                   optimized_steps=0,plus_inputs=0,new_rollouts=0))


def verify(job):
    slurm_done(job)
    p = checked()
    result=BASE/f"GPU_{job}_references/completed.json"
    d=read(result)
    assert d["plan"]==p["identity_sha256"] and d["new_rollouts"]==d["plus_inputs"]==d["optimized_steps"]==0
    source=gallery.checked()
    for split,fields in d["artifacts"].items():
        assert sha(fields["path"])==fields["sha256"]
        with np.load(fields["path"],allow_pickle=False) as f:
            ids=f["ids"].tolist()
            vectors=f["vectors"]
        expected=sorted({q[k] for q in p["training_pairs"] for k in ARMS}) if split=="train" else sorted({
            q["anchor"] for q in p["held_cross_scene"]})
        assert ids==expected and all(source["object_sites"][i]["window"]["split"]==split for i in ids)
        assert vectors.shape==(len(ids),2048) and vectors.dtype==np.float32
        np.testing.assert_allclose(np.linalg.norm(vectors,axis=1),1,rtol=0,atol=2e-6)
    target=BASE/"verified_references.json"
    assert not target.exists()
    write(target,dict(**d,retrieval_job=job,receipt_sha256=sha(result),training_and_held_disjoint=True))
    print("INDEPENDENT_NATIVE_REFERENCE_VERIFICATION",{k:v["sites"] for k,v in d["artifacts"].items()},flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("freeze","extract","verify"))
    a.add_argument("arg",nargs="*")
    v=a.parse_args()
    {"freeze":freeze,"extract":extract,"verify":verify}[v.stage](*v.arg)
