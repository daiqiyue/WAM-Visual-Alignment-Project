"""Fit action-sensitive and equal-rank feature-variance directions on original clean demos."""

from argparse import ArgumentParser
from collections import defaultdict
from math import prod, sqrt
import os
from pathlib import Path

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v375_current_spatial_envelope.spatial import POSITIONS
from v376_spatial_band_causality.probe import packed
from v378_state_conditioned_memory import condition
from v384_patch_detail_alignment import screen as old

from . import operators


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
METHODS = ("action_subspace", "variance_subspace")


def freeze():
    assert not PLAN.exists()
    operators.fixture()
    parent = old.checked()
    prior = read(old.BASE / "independent_stage_20261122.json")
    assert not prior["qualified_for_direct_dev"]
    manifests = (BASE.parent.parent/"dataset_split_v3.json", old.PLAN, old.BASE/"independent_stage_20261122.json",
                 Path(__file__), Path(operators.__file__), BASE/"GPU.sbatch", BASE/"AUDIT.sbatch",
                 BASE.parent/"v7/readout.py", Path(parent["action_reference"]))
    plan = dict(utc=now(), checkpoint=parent["checkpoint"], groups=parent["groups"], validation=parent["validation"],
                pose_bank=parent["pose_bank"], pose_sha256=parent["pose_sha256"], clean_limit=parent["clean_limit"],
                action_reference=parent["action_reference"], methods=METHODS, rank=operators.RANK, sketch=operators.SKETCH_SIZE,
                basis_input="one fixed original fit window per demonstration; first four labelled clean translations; exact native sampler",
                variance_control="same windows; per-task centred clean feature variance, equal rank and calibration",
                source_inputs="original clean LIBERO-10 only", optimizer_updates=0, plus_inputs=0,
                sources={str(f):sha(f) for f in manifests})
    plan["identity_sha256"] = digest(plan)
    write(PLAN,plan)
    print("LOCKED_JOINT_ACTION_SUBSPACE",plan["identity_sha256"],flush=True)


def checked():
    plan = read(PLAN)
    assert digest({k:v for k,v in plan.items() if k!="identity_sha256"}) == plan["identity_sha256"]
    assert plan["optimizer_updates"]==plan["plus_inputs"]==0
    assert all(sha(f)==h for f,h in plan["sources"].items())
    return plan


def source_item(data, task, group, episode, frame):
    item = data.at(dict(episode_index=episode, frame=frame, task_index=int(task), split="train"))
    assert item["split"] == "train" and item["current"].instruction == group["instruction"]
    return item


def joint_basis(rt, data, plan, indices):
    from v273_wrist_region_action_causality import diagnose as native

    device = indices.device
    shape = (operators.SKETCH_SIZE, prod(operators.CURRENT_SHAPE))
    gradients, variance = [torch.zeros(shape,device=device) for _ in range(2)]
    generator = torch.Generator().manual_seed(385)
    rows = []
    for task, group in plan["groups"].items():
        fits = [episode for episode in group["episodes"] if episode["role"]=="fit"]
        feature_sum = torch.zeros(shape[-1],device=device)
        weights_sum = torch.zeros(shape[0],device=device)
        for i, ep in enumerate(fits):
            number = ep["episode"]
            frame = ep["frames"][number%4]
            item = source_item(data,task,group,number,frame)
            seed = 375000+number*4096+frame
            view = native.memory(rt,item["current"],seed)
            values = packed(view,indices).flatten()
            grad, loss, exact = operators.action_loss_gradient(rt,item,view,seed,verify=i==0)
            g = packed(grad,indices).flatten()
            norm = g.norm()
            assert norm.isfinite() and norm > 0
            w = torch.randn(shape[0],generator=generator).to(device) / sqrt(len(fits))
            operators.sketched_add(gradients,w,g/norm)
            operators.sketched_add(variance,w,values)
            feature_sum += values
            weights_sum += w
            rows.append(dict(episode=number,frame=frame,task=int(task),first_four_xyz_loss=loss,
                             joint_current_gradient_norm=float(norm),native_forward_checked=i==0,max_error=exact))
        operators.sketched_add(variance,-weights_sum,feature_sum/len(fits))
        print("ACTION_SUBSPACE_BASIS",task,len(fits),flush=True)
    assert len(rows)==len({x["episode"] for x in rows})==234
    assert sum(x["native_forward_checked"] for x in rows)==10
    return {key:operators.compact_axes(x).half() for key,x in zip(METHODS,(gradients,variance),strict=True)},rows


def expand(value,device):
    axes = operators.reload_axes(torch.as_tensor(value,device=device))
    assert axes.shape==(operators.RANK,prod(operators.CURRENT_SHAPE))
    torch.testing.assert_close(axes@axes.T,torch.eye(operators.RANK,device=device),rtol=0,atol=4e-4)
    return axes


def fit_centres(rt, data, plan, indices, axes, old_pose):
    from v273_wrist_region_action_causality import diagnose as native

    banks = {method:{} for method in METHODS}
    for task, group in plan["groups"].items():
        features, poses = defaultdict(list),defaultdict(list)
        for row in group["episodes"]:
            records, states = [], []
            episode = row["episode"]
            for frame in row["frames"]:
                obs = source_item(data,task,group,episode,frame)["current"]
                current = packed(native.memory(rt,obs,375000+episode*4096+frame),indices)
                records.append(torch.stack([operators.projected(current,axes[k]) for k in METHODS]))
                states.append(obs.proprio)
            features[row["role"]].append(torch.stack(records))
            poses[row["role"]].append(torch.as_tensor(np.stack(states), device=indices.device))
        training, calibration = torch.cat(features["fit"]),torch.stack(features["calibrate"])
        for i,method in enumerate(METHODS):
            name = group["instruction"]
            banks[method][name] = operators.fit(old_pose[name],torch.cat(poses["fit"]),training[:,i],
                                               torch.stack(poses["calibrate"]),calibration[:,:,i])
        print("ACTION_SUBSPACE_CENTRES",task,len(poses["fit"]),len(poses["calibrate"]),flush=True)
    assert data.coverage_report()["unique_windows"]==1232
    return banks


def policy_memory(memory, obs, indices, axes, row):
    current = packed(memory,indices)
    coefficient = operators.projected(current,axes)
    pose = torch.as_tensor(obs.proprio,device=indices.device)
    delta,support = operators.correction(coefficient,row,pose)
    return operators.apply(memory,current,delta,axes,indices),dict(support=support,changed=delta is not None)


def validate(rt, plan, indices, axes, banks):
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses
    from v273_wrist_region_action_causality import diagnose as native

    data = Windows("validation")
    known = {r["index"]:r for r in read(plan["action_reference"])["rows"]}
    rows = []
    for i in plan["validation"]:
        item = data.get(i)
        assert item["split"]=="validation" and item["episode_index"]==known[i]["episode"]
        obs,seed = item["current"],168000+i
        memory = native.memory(rt,obs,seed)
        raw = native.action(rt,obs,seed,memory)
        errors, evidence = {"native":losses(rt,raw,item)},{}
        np.testing.assert_allclose(errors["native"],known[i]["errors"]["native"],atol=1e-9,rtol=2e-6)
        for method in METHODS:
            aligned, evidence[method] = policy_memory(memory,obs,indices,axes[method],banks[method][obs.instruction])
            value = native.action(rt,obs,seed,aligned) if aligned is not memory else raw
            evidence[method]["changed_actual_action"] = not np.array_equal(value,raw)
            errors[method] = losses(rt,value,item)
        rows.append(dict(index=i,episode=item["episode_index"],task=item["task_index"],errors=errors,evidence=evidence))
    assert data.coverage_report()["unique_episodes"]==71
    return rows


def assets(receipt,device):
    assert tuple(receipt["assets"])==METHODS
    axes, banks = {},{}
    for method, files in receipt["assets"].items():
        assert all(sha(p)==digest_value for p,digest_value in files.items())
        direction,bounds = list(files)
        axes[method] = expand(np.load(direction,allow_pickle=False),device)
        banks[method] = condition.load(bounds,device)
    return axes,banks


@torch.no_grad()
def run():
    from v6.data import Windows
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    plan,spec = checked(),gallery.checked()
    out = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"; out.mkdir()
    rt = native.restored(out,plan,spec["source_checkpoint"],spec)
    stamp = FrozenCheckpointFingerprint(); before = stamp(rt.model)
    assert before == spec["source_checkpoint"]["fingerprint"]
    rt.model.eval().requires_grad_(False)
    data = Windows("train")
    indices = POSITIONS.cuda().reshape(-1)
    assert sha(plan["pose_bank"])==plan["pose_sha256"]
    old_pose = condition.load(plan["pose_bank"],"cuda")
    halves, diagnostics = joint_basis(rt,data,plan,indices)
    write(out/"basis_receipt.json",dict(plan=plan["identity_sha256"],original_fit_samples=diagnostics,optimizer_updates=0))
    axes = {k:expand(v,"cuda") for k,v in halves.items()}
    banks = fit_centres(rt,data,plan,indices,axes,old_pose)
    files = {}
    for method in METHODS:
        directions,bounds = out/f"{method}.npy",out/f"{method}_bounds.npz"
        np.save(directions,halves[method].cpu().numpy(),allow_pickle=False)
        np.savez_compressed(bounds,**condition.array_dict(banks[method]))
        files[method] = {str(f):sha(f) for f in (directions,bounds)}
    receipt = dict(plan=plan["identity_sha256"],assets=files,coverage=data.coverage_report(),
                   basis_sha256=sha(out/"basis_receipt.json"),plus_inputs=0,validation_inputs=0,optimizer_updates=0)
    write(out/"fit_completed.json",receipt)
    reread,reread_banks = assets(receipt,"cuda")
    assert all(torch.equal(reread[k],axes[k]) for k in METHODS)
    assert all(torch.equal(reread_banks[k][n][f],t) for k in METHODS for n,row in banks[k].items() for f,t in row.items())
    del axes,halves,banks
    rows = validate(rt,plan,indices,reread,reread_banks)
    assert before==stamp(rt.model) and not any(p.grad is not None for p in rt.model.parameters())
    write(out/"completed.json",dict(utc=now(),plan=plan["identity_sha256"],node=node["NodeList"],frozen=True,
                                    asset_receipt=sha(out/"fit_completed.json"),rows=rows,plus_inputs=0,optimizer_updates=0))


def audit(job):
    slurm_done(job)
    plan = checked()
    root = BASE/f"GPU_{job}"; report = root/"completed.json"
    raw = read(report); fit = read(root/"fit_completed.json"); basis = read(root/"basis_receipt.json")
    assert raw["frozen"] and raw["plan"]==fit["plan"]==basis["plan"]==plan["identity_sha256"]
    assert raw["asset_receipt"]==sha(root/"fit_completed.json") and fit["basis_sha256"]==sha(root/"basis_receipt.json")
    assert raw["plus_inputs"]==fit["plus_inputs"]==fit["validation_inputs"]==raw["optimizer_updates"]==fit["optimizer_updates"]==0
    assert all(sha(f)==h for files in fit["assets"].values() for f,h in files.items())
    eps = {e["episode"]:e["frames"] for g in plan["groups"].values() for e in g["episodes"] if e["role"]=="fit"}
    observed = basis["original_fit_samples"]
    assert len(observed)==len(eps)==234 and set(eps)=={r["episode"] for r in observed}
    assert all(r["frame"]==eps[r["episode"]][r["episode"]%4] and r["max_error"]==0 for r in observed)
    assert sum(r["native_forward_checked"] for r in observed)==10
    cohort = defaultdict(list)
    for row in raw["rows"]:
        cohort[row["episode"]].append(row)
    assert [r["index"] for r in raw["rows"]]==plan["validation"] and len(cohort)==71
    all_train = {e["episode"] for group in plan["groups"].values() for e in group["episodes"]}
    assert set(fit["coverage"]["episodes"])==all_train and len(all_train)==308 and fit["coverage"]["unique_windows"]==1232
    assert not cohort.keys() & all_train and all(len(rs)==2 for rs in cohort.values())
    errors = {k:np.mean([np.mean([r["errors"][k] for r in rs],axis=0) for rs in cohort.values()],axis=0)
              for k in ("native",*METHODS)}
    result = {k:dict(errors=errors[k].tolist(),relative_to_native=(errors[k]/errors["native"]).tolist(),
                     windows_action_changed=sum(r["evidence"][k]["changed_actual_action"] for r in raw["rows"])) for k in METHODS}
    passed = all(max(result[k]["relative_to_native"])<=plan["clean_limit"] for k in METHODS)
    proof = dict(utc=now(),job=job,plan=plan["identity_sha256"],source_sha256=sha(report),fit_receipt=str(root/"fit_completed.json"),
                 fit_sha256=raw["asset_receipt"],native_errors=errors["native"].tolist(),methods=result,qualified=passed,
                 optimizer_updates=0,plus_inputs=0,fit_episodes=308,basis_episodes=234,validation_episodes=71,validation_windows=142)
    write(BASE/"verified.json",proof)
    print(proof,flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("freeze","run","audit")); cli.add_argument("args",nargs="*")
    args = cli.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[args.mode](*args.args)
