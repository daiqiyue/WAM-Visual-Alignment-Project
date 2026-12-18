"""Test whether observed visual structure predicts a cleaner feature centre."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v375_current_spatial_envelope import spatial
from v378_state_conditioned_memory import condition
from v380_multiband_state_memory import operators as bands, screen as pose_only

from . import operators


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"


def freeze():
    assert not PLAN.exists()
    operators.fixture()
    earlier,proof = pose_only.checked(),read(pose_only.BASE/"verified.json")
    assert proof["plan"]==earlier["identity_sha256"] and proof["plus_inputs"]==proof["optimizer_updates"]==0
    assert sha(proof["fit"])==proof["fit_sha256"]
    baseline = pose_only.BASE/f"GPU_{proof['job']}/completed.json"
    assert sha(baseline)==proof["source_sha256"]
    inputs = (Path(__file__),Path(operators.__file__),BASE/"GPU.sbatch",BASE/"AUDIT.sbatch",pose_only.PLAN,
              pose_only.BASE/"verified.json",baseline,operators.ASSET/"config.json",
              operators.ASSET/"model.safetensors",Path(bands.__file__))
    p = dict(utc=now(),checkpoint=earlier["checkpoint"],groups=earlier["groups"],validation=earlier["validation"],
             pose_bank=proof["fit"],pose_bank_sha256=proof["fit_sha256"],action_reference=str(baseline),
             clean_action_limit=earlier["clean_limit"],min_centre_gain=.02,
             feature_method="frozen current two-view DINOv2, native 16x16 grid pooled 2x2 per view with view mean removed",
             comparator="same pose bank, residual adds current DINOv2 on supported states",
             original_clean_only=True,optimizer_updates=0,plus_inputs=0,
             sources={str(f):sha(f) for f in inputs})
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print("LOCKED_DINO_CONDITIONAL_CLEAN_CENTRE",p["identity_sha256"],flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    assert p["original_clean_only"] and p["optimizer_updates"]==p["plus_inputs"]==0
    return p


def fit(rt,p,basis,teacher,pose_bank):
    from v6.data import Windows
    from v273_wrist_region_action_causality import diagnose as native

    data,bank = Windows("train"),{}
    for task,group in p["groups"].items():
        labels,features,poses = [],defaultdict(list),defaultdict(list)
        for ep in group["episodes"]:
            frame_feat, frame_pose = [],[]
            for t in ep["frames"]:
                item = data.at(dict(episode_index=ep["episode"],frame=t,task_index=int(task),split="train"))
                obs = item["current"]
                assert item["split"]=="train" and obs.instruction==group["instruction"]
                frame_feat.append(teacher(obs))
                frame_pose.append(obs.proprio)
                if ep["role"]=="fit":
                    seed = 375000+ep["episode"]*4096+t
                    labels.append(spatial.project(native.memory(rt,obs,seed),basis))
            features[ep["role"]].append(torch.stack(frame_feat))
            poses[ep["role"]].append(torch.as_tensor(np.stack(frame_pose),device=basis.device))
        instruction = group["instruction"]
        bank[instruction] = operators.fit(pose_bank[instruction],torch.cat(poses["fit"]),
                                         torch.cat(features["fit"]),torch.stack(labels),
                                         torch.stack(poses["calibrate"]),torch.stack(features["calibrate"]))
        print("DINO_CONDITIONAL_CLEAN_TASK",task,len(labels),len(poses["calibrate"]),flush=True)
    coverage = data.coverage_report()
    assert coverage["unique_episodes"]==308 and coverage["unique_windows"]==1232
    return bank,coverage


def validate(rt,p,basis,teacher,pose_bank,visual_bank):
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses
    from v273_wrist_region_action_causality import diagnose as native

    data = Windows("validation")
    source = {r["index"]:r for r in read(p["action_reference"])["rows"]}
    results = []
    for i in p["validation"]:
        item = data.get(i)
        assert item["split"]=="validation" and item["episode_index"]==source[i]["episode"]
        obs,seed = item["current"],168000+i
        name = obs.instruction
        rt_memory = native.memory(rt,obs,seed)
        coeff = spatial.project(rt_memory,basis)
        before = perf_counter()
        appearance = teacher(obs)
        torch.cuda.synchronize()
        seconds = perf_counter()-before
        q = pose_bank[name]
        pose = torch.as_tensor(obs.proprio,device="cuda",dtype=torch.float32)
        initial,new,support,visual_support = operators.centre(q,visual_bank[name],pose,appearance)
        old,count0,_ = bands.transform(rt_memory,basis,coeff,q,obs.proprio)
        mod,count1 = operators.transform(rt_memory,basis,coeff,q,new,support)
        raw = native.action(rt,obs,seed,rt_memory)
        old_action = native.action(rt,obs,seed,old) if any(count0) else raw
        new_action = native.action(rt,obs,seed,mod) if any(count1) else raw
        if not visual_support:
            assert np.array_equal(old_action,new_action)
        metrics = [losses(rt,a,item) for a in (raw,old_action,new_action)]
        for a,key in zip(metrics[:2],("native","all_bands"),strict=True):
            np.testing.assert_allclose(a,source[i]["errors"][key],atol=1e-9,rtol=2e-6)
        residuals = [float(bands.band_distance(coeff-v,q["spread"]).mean()) for v in (initial,new)]
        results.append(dict(index=i,episode=item["episode_index"],action_mae=metrics,
                            centre_residual=residuals,pose_supported=support,visual_supported=visual_support,
                            candidate_changed_from_pose=not np.array_equal(new_action,old_action),encoder_seconds=seconds))
    return results


@torch.no_grad()
def run():
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p,spec = checked(),gallery.checked()
    assert sha(p["pose_bank"])==p["pose_bank_sha256"]
    out = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = native.restored(out,p,spec["source_checkpoint"],spec)
    stamp = FrozenCheckpointFingerprint()
    before = stamp(rt.model)
    assert before==spec["source_checkpoint"]["fingerprint"]
    rt.model.eval().requires_grad_(False)
    teacher = operators.Descriptor()
    basis = bands.basis("cuda")
    pose_bank = condition.load(p["pose_bank"],"cuda")
    bank,coverage = fit(rt,p,basis,teacher,pose_bank)
    artifact = out/"visual_residual_bank.npz"
    np.savez_compressed(artifact,**condition.array_dict(bank))
    fit_sha256 = sha(artifact)
    write(out/"fit_completed.json",dict(utc=now(),plan=p["identity_sha256"],fit=str(artifact),
                                         sha256=fit_sha256,bytes=artifact.stat().st_size,coverage=coverage,
                                         validation_inputs=0,plus_inputs=0,optimizer_updates=0))
    restored = condition.load(artifact,"cuda")
    assert all(torch.equal(x,restored[name][k]) for name,row in bank.items() for k,x in row.items())
    del bank
    rows = validate(rt,p,basis,teacher,pose_bank,restored)
    assert stamp(rt.model)==before and sha(artifact)==fit_sha256
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],node=node["NodeList"],frozen=True,
                                     fit_sha256=fit_sha256,rows=rows,optimizer_updates=0,plus_inputs=0))


def audit(job):
    slurm_done(job)
    p = checked()
    root = BASE/f"GPU_{job}"
    source = root/"completed.json"
    raw,fit = read(source),read(root/"fit_completed.json")
    assert raw["frozen"] and raw["optimizer_updates"]==raw["plus_inputs"]==0
    assert fit["validation_inputs"]==fit["plus_inputs"]==fit["optimizer_updates"]==0
    assert fit["plan"]==raw["plan"]==p["identity_sha256"] and raw["fit_sha256"]==fit["sha256"]==sha(fit["fit"])
    rows = raw["rows"]
    assert [r["index"] for r in rows]==p["validation"]
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["episode"]].append(r)
    assert len(grouped)==71 and not set(grouped)&set(fit["coverage"]["episodes"])
    assert fit["coverage"]["unique_episodes"]==308 and fit["coverage"]["unique_windows"]==1232
    errors = np.asarray([np.mean([v["action_mae"] for v in a],axis=0) for a in grouped.values()]).mean(0)
    centres = np.asarray([np.mean([v["centre_residual"] for v in a],axis=0) for a in grouped.values()])
    assert np.isfinite(errors).all() and np.isfinite(centres).all()
    ratio = errors/errors[0]
    reach = float(1-centres.mean(0)[1]/centres.mean(0)[0])
    passed = bool(reach>=p["min_centre_gain"] and (ratio[2]<=p["clean_action_limit"]).all())
    report = dict(utc=now(),job=job,plan=p["identity_sha256"],source_sha256=sha(source),
                  fit=fit["fit"],fit_sha256=fit["sha256"],fit_bytes=fit["bytes"],qualified=passed,
                  original_clean_only=True,windows=len(rows),episodes=len(grouped),action_ratios=ratio.tolist(),
                  centre_residual=centres.mean(0).tolist(),centre_relative_gain=reach,
                  pose_support=sum(x["pose_supported"] for x in rows),visual_support=sum(x["visual_supported"] for x in rows),
                  modified_actions=sum(x["candidate_changed_from_pose"] for x in rows),
                  encoder_median_ms=float(np.median([x["encoder_seconds"] for x in rows])*1000),
                  plus_inputs=0,optimizer_updates=0)
    write(BASE/"verified.json",report)
    print(report,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","run","audit"))
    parser.add_argument("args",nargs="*")
    a=parser.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[a.mode](*a.args)
