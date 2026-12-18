"""Train matched cross-scene and same-scene native representation objectives."""

from argparse import ArgumentParser
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v179_dense_wrist_alignment.qualify import direct_wrist
from v216_contact_direct.live_readback import json_lines
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import evaluate, train
from v360_cross_scene_object_identity import probe as gallery

from . import prepare


BASE = prepare.BASE
ARMS = prepare.ARMS


def build():
    train.assert_training_allowed()
    p, origin = prepare.checked(), train.checked()
    reference_file = BASE/"verified_references.json"
    reference = read(reference_file)
    assert reference["plan"]==p["identity_sha256"] and reference["training_and_held_disjoint"]
    assert reference["source_checkpoint"]==origin["checkpoint"]["receipt"]["sha256"]
    slurm_done(reference["retrieval_job"])
    files = (Path(__file__), prepare.PLAN, reference_file, BASE/"ROLLOUT.sbatch", BASE/"DEVELOPMENT_CPU.sbatch")
    receipts = {r["path"]:r["sha256"] for r in reference["artifacts"].values()}
    assert all(sha(f)==h for f,h in receipts.items())
    for arm in ARMS:
        plan = {k:v for k,v in origin.items() if k not in ("utc","identity_sha256","sources")}
        plan.update(utc=now(),scene_reference=arm,design=p["identity_sha256"],frozen_bank=reference["artifacts"],
                    optimizing_only_original_clean=True,teacher_in_deployment=False,
                    sources={**origin["sources"],**receipts,**{str(f):sha(f) for f in files}})
        plan["identity_sha256"]=digest(plan)
        path = BASE/arm/"plan.json"
        assert not path.exists()
        write(path,plan)
        (path.parent/"DEVELOPMENT_GPU.sbatch").symlink_to(BASE/"ROLLOUT.sbatch")
        (path.parent/"DEVELOPMENT_CPU.sbatch").symlink_to(BASE/"DEVELOPMENT_CPU.sbatch")
    print("TWO_MATCHED_FROZEN_TARGET_POLICIES",len(p["training_pairs"]),flush=True)


def context(plan):
    import torch
    from v6.data import Windows

    design = prepare.checked()
    src = gallery.checked()
    assert plan["design"] == design["identity_sha256"] and design["site_source"]==src["identity_sha256"]
    bank = {}
    for split,r in plan["frozen_bank"].items():
        with np.load(r["path"],allow_pickle=False) as f:
            ids = f["ids"].tolist()
            vectors = torch.as_tensor(f["vectors"],device="cuda")
            bank[split]=dict(zip(ids,vectors,strict=True))
    with np.load(gallery.MASKS,allow_pickle=False) as f:
        masks = f["coverage"]
    return dict(spec=design,sites=src["object_sites"],masks=masks,bank=bank,auxiliary=Windows("train"),
                arm=plan["scene_reference"])


def margin(rt,data,config,pair,split,reference,seed):
    import torch

    a,b = pair["positive"],pair["negative"]
    source = config["sites"]
    a_site,b_site = source[a],source[b]
    assert a_site["window"] == b_site["window"] and a_site["window"]["split"] == split
    assert a_site["view"] == b_site["view"] == prepare.VIEW
    item = data.at(a_site["window"])
    f,meta = rt.action_conditioning_pass(item["current"],seed)
    assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external","wrist"]
    memory = rt.memories(f,item["current"])[0]
    mask = torch.as_tensor(config["masks"][[a,b]].astype(np.float32),device=memory.device)
    v = prepare.pooled(memory,mask)
    reference_vector = config["bank"][split][reference]
    assert not reference_vector.requires_grad
    return (v[0]-v[1])@reference_vector,memory


def step(rt,opt,data,record,config,weight,enabled,inspect=False):
    import torch
    from torch.nn import functional as F

    index = record["index"]
    item = data.at(record["window"])
    assert item["split"]=="train" and item["key"]==record["key"] and rt.teacher is None
    rt.train_mode()
    opt.zero_grad(set_to_none=True)
    action,_ = train.actor_memory(rt,item,index)
    action.backward()
    video = None
    if item["future_valid"].all():
        ordinary_video = rt.video_training_pass(item["current"],item["future_rgb"],110000+index)
        ordinary_video.backward()
        video = float(ordinary_video.detach())
    location = config["spec"]["auxiliary_steps"].get(str(index))
    auxiliary = geometry = gradient = None
    assert location is None or enabled
    if location is not None:
        p = config["spec"]
        pair = p["training_pairs"][location]
        arm = config["arm"]
        parameters = [w for w in rt.e.transformer.parameters() if w.requires_grad]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            score,memory = margin(rt,config["auxiliary"],config,pair,"train",pair[arm],454000+index)
            loss = F.softplus(-score/p["similarity_temperature"])
            probes = [memory] if inspect else []
            gradients = torch.autograd.grad(weight*loss,[*probes,*parameters],allow_unused=True)
        if inspect:
            direct_wrist(gradients[0])
        parts = gradients[len(probes):]
        ordinary,raw = train.norms([w.grad for w in parameters]),train.norms(parts)
        scale = min(1.,p["auxiliary_video_lora_fraction"]*ordinary/raw) if raw else 1.
        applied = raw*scale
        with torch.no_grad():
            for w,g in zip(parameters,parts,strict=True):
                if g is not None:
                    if w.grad is None:
                        w.grad = g.detach()*scale
                    else:
                        w.grad.add_(g,alpha=scale)
        assert np.isfinite([ordinary,raw,applied]).all()
        assert 0<=applied<=p["auxiliary_video_lora_fraction"]*ordinary+1e-8
        geometry=dict(pair=location,anchor=pair[arm],signed_margin=float(score.detach()),ordinary=ordinary,
                      raw=raw,applied=applied)
        auxiliary=float(loss.detach())
        if inspect:
            assert applied>0
            gradient=dict(video_lora=applied,future_direct_zero=True,wrist_current_only=True)
    clip=torch.nn.utils.clip_grad_norm_([w for w in rt.model.parameters() if w.requires_grad],1.)
    assert torch.isfinite(clip) and torch.isfinite(action)
    opt.step()
    return dict(step=index+1,key=item["key"],action=float(action.detach()),video=video,
                spatial=auxiliary,gradient=gradient,region=geometry)


def validate(rt,targets,plan,subset=False,action_reference=None):
    import torch
    from v6.data import Windows

    rt.model.eval()
    data = Windows("validation")
    ids = plan["validation_indices"][::14] if subset else plan["validation_indices"]
    rows = []
    with torch.no_grad():
        for j,i in enumerate(ids):
            item = data.get(i)
            if action_reference is None:
                a,b = train.losses(rt,rt.predict_action(item["current"],168000+i),item)
            else:
                saved = action_reference[j]
                assert saved["key"]==item["key"]
                a,b = saved["mae"],saved["first_four"]
            rows.append(dict(index=i,key=item["key"],episode=item["episode_index"],mae=a,first_four=b))
        examples = []
        for r in targets["spec"]["held_cross_scene"]:
            value,_ = margin(rt,data,targets,r,"validation",r["anchor"],584000+r["positive"])
            examples.append(dict(episode=r["query_episode"],value=float(value.cpu())))
    assert len(examples)==37
    rows[0]["held_cross_scene"] = examples
    return rows


@contextmanager
def branch(arm):
    assert arm in ARMS
    root = BASE/arm
    destination = root/"development"
    with (patch.multiple(train,BASE=root,PLAN=root/"plan.json"),
          patch.multiple(evaluate,BASE=root,OUT=destination,REGISTRY=destination/"registry.json")):
        p=train.checked()
        assert p["scene_reference"]==arm
        yield p


def run(mode,arm,prior=None):
    with branch(arm) as p:
        fixed_weight=prepare.checked()["auxiliary_weight"]
        if mode=="full":
            audit=read(train.BASE/"verified_smoke.json")
            assert prior==audit["training_job"] and audit["plan"]==p["identity_sha256"]
        with patch.multiple(train,step=step,validate=validate,teacher_model=partial(context,p),
                            calibrate=lambda *_:(fixed_weight,[])):
            train.run(mode,prior)


def validate_trace(arm, mode, job):
    slurm_done(job)
    with branch(arm) as p:
        stage=16 if mode=="smoke" else 5000
        out=train.BASE/f"GPU_{job}_{mode}"
        doc,trace=out/"completed.json",out/"updates.jsonl"
        d=read(doc)
        assert d["plan"]==p["identity_sha256"] and d["actual_updates"]==stage and d["restore_exact"]
        assert d["only_original_clean"] and d["no_teacher_in_policy"] and d["shared_writes"]==0
        assert sha(trace)==d["trace_sha256"] and sha(d["point"]["receipt"]["path"])==d["point"]["receipt"]["sha256"]
        rows=json_lines(trace)
        assert len(rows)==stage
        design=prepare.checked()
        for r,spec in zip(rows,p["schedule"][:stage],strict=True):
            assert (r["step"],r["key"])==(spec["index"]+1,spec["key"])
            ix=design["auxiliary_steps"].get(str(spec["index"]))
            record=r["region"]
            assert (record is None)==(ix is None)
            if record:
                assert record["pair"]==ix and record["anchor"]==design["training_pairs"][ix][arm]
                assert 0<=record["applied"]<=.15*record["ordinary"]+1e-8
        assert rows[3]["gradient"]["future_direct_zero"] and rows[3]["gradient"]["video_lora"]>0
        result=dict(utc=now(),plan=p["identity_sha256"],training_job=job,point=d["point"],
                    only_original_clean=True,no_teacher_in_policy=True,actual_updates=stage,
                    complete_restore=True,auxiliary_updates=stage//4,sources={str(x):sha(x) for x in (doc,trace)})
        if mode=="full":
            previous=read(train.BASE/"verified_smoke.json")
            old=train.BASE/f"GPU_{previous['training_job']}_smoke/updates.jsonl"
            assert rows[:16]==json_lines(old) and d["coverage"]["unique_episodes"]==308
        path=train.BASE/("verified_smoke.json" if mode=="smoke" else "verified.json")
        assert not path.exists()
        write(path,result)
        print("NATIVE_SCENE_TRAINING_VERIFIED",arm,mode,stage,flush=True)


def dispatch(arm,job):
    with branch(arm):
        shared=evaluate.shared
        original=shared.submit

        def submit(args):
            assert Path(args[-3])==train.BASE/"GPU.sbatch"
            return original([*args[:-3],str(BASE/"ROLLOUT.sbatch"),arm,*args[-2:]])

        with patch.object(shared,"submit",submit):
            evaluate.dispatch(job)


def score(arm,alias,shard):
    assert alias==evaluate.ARM
    with branch(arm),evaluate.evaluator(alias),patch.object(evaluate.RENDERER,"score_cases",
                                           evaluate.shared.hard.compact_video.score_cases):
        evaluate.RUNNER.score(int(shard))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("build","run","audit","dispatch","score"))
    p.add_argument("args",nargs="*")
    a=p.parse_args()
    {"build":build,"run":run,"audit":validate_trace,"dispatch":dispatch,"score":score}[a.stage](*a.args)
