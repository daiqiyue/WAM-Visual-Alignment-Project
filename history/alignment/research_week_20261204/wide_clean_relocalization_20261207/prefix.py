"""Read frozen search heads at exact archived official observations."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

import numpy as np
from scipy.special import expit

from fit import (CAMERAS,HERE,PROJECT,SCENE,SPLIT,candidate_features,digest,infer,kernel_prior,lattice,
                 read,write)

OLD_PLAN=Path("/path/to/reports/cosmos_preclosure_view_fusion_dec07/shadow_lock.json")
ORIGINAL=PROJECT/"preclosure_reobserve/heads.json"
PLAN=HERE/"prefix_lock.json"
SHARDS=6
MIN_SHIFT_CM=2.
ARMS=("first","current_narrow","wide","fixed","adaptive")


def freeze():
    result=read(HERE/"verified.json")
    proof=read(HERE/"independent.json")
    assert result["advanced"] and proof["result"]==digest(HERE/"verified.json")
    assert result["model"]==digest(HERE/"weights.json")
    assert result["new_policy_scores"]==result["plus_training_inputs"]==result["protected_cases_read"]==0
    old=read(OLD_PLAN)
    assert old["protected_cases_read"]==old["plus_training_inputs"]==old["new_policy_rollouts"]==0
    files=[Path(__file__),HERE/"prefix_protocol.md",HERE/"prefix_gpu.sh",OLD_PLAN,ORIGINAL,HERE/"fit.py",
           HERE/"weights.json",HERE/"verified.json",HERE/"independent.json",SCENE,CAMERAS,SPLIT,
           PROJECT/"clean_appearance_router/certified_replica_renderer.py",
           PROJECT.parent/"expanded_plus/environment.py"]
    cases={}
    weights=read(HERE/"weights.json")
    for cid,r in old["cases"].items():
        if r["category"] not in {"Clean","Background Textures"}:
            continue
        assert all(e["role"] in weights["heads"][str(r["task"])] for e in r["events"])
        for key in ("reference","actions","initial"):
            p=r[key]
            assert digest(p)==old["files"][p]
            files.append(Path(p))
        cases[cid]=r
    categories={k:sorted(c for c in cases if cases[c]["category"]==k) for k in ("Clean","Background Textures")}
    assert [len(v) for v in categories.values()]==[15,40]
    assert [sum(len(cases[c]["events"]) for c in v) for v in categories.values()]==[20,60]
    pilot=[ids[0] for ids in categories.values()]
    remaining=sorted(set(cases)-set(pilot))
    groups=[pilot,*[remaining[i::SHARDS] for i in range(SHARDS)]]
    write(PLAN,dict(sources={str(p):digest(p) for p in files},cases=cases,groups=groups,
                    min_shift_cm=MIN_SHIFT_CM,new_policy_rollouts=0,plus_training_inputs=0,protected_cases_read=0))
    print("Exact old observations locked",list(map(len,groups)),flush=True)


def load():
    lock=read(PLAN)
    assert all(digest(p)==d for p,d in lock["sources"].items())
    assert lock["new_policy_rollouts"]==lock["plus_training_inputs"]==lock["protected_cases_read"]==0
    return lock


def stored(lock):
    receipts={}
    for p in sorted(HERE.glob("prefix_GPU_*.json")):
        item=read(p)
        assert item["lock"]==digest(PLAN)
        for r in item["rows"]:
            cid=r["case"]
            assert cid in lock["cases"] and cid not in receipts
            receipts[cid]=r
    return receipts


def models():
    h=read(HERE/"weights.json")
    cooked={}
    for task,roles in h["heads"].items():
        b=h["bounds"][task]
        points=lattice(np.asarray(b["low"]),np.asarray(b["high"]))
        cooked[task]={}
        for name,model in roles.items():
            prior=kernel_prior(points,np.asarray(model["wide_prior_positions"]))
            cooked[task][name]=(points,dict(model["wide"],prior=prior))
    return cooked,h["blends"]


def run(slot):
    from PIL import Image
    from expanded_plus.environment import bind_renderer,current_observation,hash_array,initialized,signature
    from research_week_20261204.clean_appearance_router import certified_replica_renderer
    from research_week_20261204.grasp_offset_transfer.visual_fit import Vision,setup
    from research_week_20261204.local_grasp_likelihood.geometry import predict
    from research_week_20261204.scene_visual.vision import features
    from v125_plus_glass_replay.exact_glass import build_fast

    assert slot in range(SHARDS+1)
    alloc=setup()
    lock=load()
    prior=stored(lock)
    if slot:
        assert set(lock["groups"][0]).issubset(prior)
    cache,blend=models()
    originals=read(ORIGINAL)["models"]
    scene=read(SCENE)
    calibration=read(CAMERAS)["camera_calibration"]
    names={str(r["task_index"]):r["instruction"] for r in read(SPLIT)["episodes"] if r["split"]=="train"}
    encoder=Vision()

    def encode(obs):
        image,wrist,pose=current_observation(obs)
        views=[np.asarray(Image.fromarray(s).resize((128,128),Image.Resampling.BOX)) for s in (image,wrist)]
        return encoder.grid(views).astype(np.float16),pose,[hash_array(image),hash_array(wrist),hash_array(pose)]

    def original_point(grid,pose,cal,head):
        p=np.asarray(head["points"])
        return predict(features(grid,pose,cal,p),np.asarray(head["prior"]),head["dino"])@p

    rows=[]
    rejected={}
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR","/tmp")) as work:
        _,factory=bind_renderer(Path(work)/"renderer")
        from libero.libero.envs import env_wrapper
        cert=certified_replica_renderer.load(certified_replica_renderer.CERTIFICATE,
                                            digest(certified_replica_renderer.CERTIFICATE))
        original_blur=env_wrapper.glass_blur
        fast=build_fast(cert["library"],original_blur)
        env_wrapper.glass_blur=lambda image,severity=1: (
            fast if 40+severity in cert["glass_codes"] else original_blur)(image,severity)
        for cid in lock["groups"][slot]:
            if cid in prior:
                continue
            r=lock["cases"][cid]
            case=r["case"]
            task=str(r["task"])
            old=read(r["reference"])
            tape=np.load(r["actions"],allow_pickle=False)
            assert tape.shape==(old["steps"],7)
            expected={e["tick"]:e for e in r["events"]}
            by_role={row["name"]:row for row in scene[task] if not row["fixed"]}
            cal=calibration[names[task]]["geometry"]
            evidence=[]
            try:
                with initialized(factory,case,10) as (env,obs):
                    first=signature(env,obs,case)
                    assert first==old["first"],sorted(k for k in first if first[k]!=old["first"][k])
                    np.testing.assert_array_equal(env.get_sim_state(),np.load(r["initial"],allow_pickle=False))
                    state=env.env.object_states_dict
                    grid,pose,hashes=encode(obs)
                    roles={e["role"] for e in r["events"]}
                    anchors={name:original_point(grid,pose,cal,by_role[name]) for name in roles}
                    initial={name:np.asarray(state[name].get_geom_state()["pos"]).copy() for name in roles}
                    for tick,action in enumerate(tape[:max(expected)],1):
                        obs,_,done,_=env.step(action.tolist())
                        assert not done and not env.check_success()
                        if tick not in expected:
                            continue
                        e=expected[tick]
                        role=e["role"]
                        grid,pose,pixel_hash=encode(obs)
                        first=anchors[role]
                        narrow=original_point(grid,pose,cal,originals[task][role])
                        gap=100*np.linalg.norm(narrow[:2]-first[:2])
                        np.testing.assert_allclose(gap,100*e["offset_m"],rtol=0,atol=.003)
                        points,wide_head=cache[task][role]
                        raw,visible=candidate_features(grid,pose,cal,points)
                        wide,signals,_=infer(wide_head,raw,visible,points,first)
                        alpha=float(expit(np.r_[1,(signals-blend["mean"])/blend["scale"]]@blend["coef"]))
                        adaptive=first+alpha*(wide-first)
                        fixed=first+blend["fixed"]*(wide-first)
                        truth=np.asarray(state[role].get_geom_state()["pos"]).copy()
                        p=dict(first=first,current_narrow=narrow,wide=wide,fixed=fixed,adaptive=adaptive)
                        errors={k:float(100*np.linalg.norm(v[:2]-truth[:2])) for k,v in p.items()}
                        evidence.append(dict(tick=tick,role=role,truth=truth.tolist(),
                                     xy_motion_cm=float(100*np.linalg.norm(truth[:2]-initial[role][:2])),
                                     positions={k:v.tolist() for k,v in p.items()},error_cm=errors,fraction=alpha,
                                     delta_cm=float(100*np.linalg.norm(adaptive[:2]-first[:2])),
                                     image_pose_hashes=pixel_hash,reproduced_offset_cm=float(gap),
                                     archived_offset_cm=float(100*e["offset_m"])))
                    assert len(evidence)==len(expected)
                rows.append(dict(case=cid,category=r["category"],rows=evidence,initial_hashes=hashes,
                                 original_actions=digest(r["actions"])))
                print("Exact exposed prefix",cid,len(evidence),flush=True)
            except (AssertionError,RuntimeError,ValueError) as error:
                rejected[cid]=repr(error)
                traceback.print_exc()
    write(HERE/f"prefix_GPU_{alloc['JobId']}.json",dict(lock=digest(PLAN),slot=slot,rows=rows,rejected=rejected,
                                                      job=alloc["JobId"],policy_actions=0))
    assert not rejected,sorted(rejected)


def report():
    lock=load()
    all_rows=stored(lock)
    assert set(all_rows)==set(lock["cases"])
    summary={}
    trigger_cases={}
    for category in ("Clean","Background Textures"):
        cases=[r for r in all_rows.values() if r["category"]==category]
        for r in cases:
            source=lock["cases"][r["case"]]
            assert r["original_actions"]==lock["sources"][source["actions"]]
            assert [(e["tick"],e["role"]) for e in r["rows"]] == [(e["tick"],e["role"]) for e in source["events"]]
        over=[(r["case"],e) for r in cases for e in r["rows"] if e["delta_cm"]>=MIN_SHIFT_CM]
        helpful={cid for cid,e in over if e["error_cm"]["first"]-e["error_cm"]["adaptive"]>=.5}
        trigger_cases[category]=sorted({cid for cid,_ in over})
        summary[category]=dict(cases=len(cases),instants=sum(len(r["rows"]) for r in cases),
               mean_case_error_cm={k:float(np.mean([np.mean([e["error_cm"][k] for e in r["rows"]]) for r in cases]))
                                   for k in ARMS},
               moved_1cm_instants=sum(e["xy_motion_cm"]>=1 for r in cases for e in r["rows"]),
               triggered_cases=trigger_cases[category],helpful_triggered_cases=sorted(helpful))
    gate=len(trigger_cases["Clean"])<=1 and len(summary["Background Textures"]["helpful_triggered_cases"])>=2
    write(HERE/"prefix_verified.json",dict(lock=digest(PLAN),summary=summary,direct_admission=gate,rows=all_rows,
                                           plus_training_inputs=0,new_policy_rollouts=0,protected_cases_read=0))
    print(summary,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","run","report"))
    p.add_argument("slot",nargs="?",type=int,default=0)
    args=p.parse_args()
    if args.mode=="run":
        run(args.slot)
    else:
        {"freeze":freeze,"report":report}[args.mode]()
