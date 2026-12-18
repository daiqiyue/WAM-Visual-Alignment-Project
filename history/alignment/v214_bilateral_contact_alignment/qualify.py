"""Verify the bilateral contact loss reaches the actual action-facing video LoRA."""

import os
from pathlib import Path
import sys

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done
from v213_bilateral_contact_readout import conditioning_audit, probe, spatial, validate


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"


def prepare():
    assert not PLAN.exists() and not os.environ.get("CUDA_VISIBLE_DEVICES")
    feature = probe.BASE/"GPU_7210394"/"completed.json"
    result_file = probe.BASE/"conditioned_spatial_verified.json"
    slurm_done("7210394")
    slurm_done("7210564")
    result = read(result_file)
    prior = probe.checked()
    assert result["plan"] == prior["identity_sha256"] and result["feature_receipt_sha256"] == sha(feature)
    scores = result["spatial_heatmap"]
    assert scores["paired_episode95"][1] < 0
    assert sum(scores["mean_per_finger"]["geometry_and_visual"]["nll"]) < sum(scores["mean_per_finger"]["geometry"]["nll"])
    rows = prior["records"]["train"]
    selected = {}
    for i in sorted(range(len(rows)), key=lambda i:digest([214, rows[i]["episode"], rows[i]["frame"]])):
        selected.setdefault(rows[i]["task"], i)
    assert len(selected) == 9
    fit_file = Path(read(feature)["assets"]["train"]["path"])
    inputs = [Path(__file__), BASE/"QUALIFY_GPU.sbatch", feature, fit_file, result_file, probe.PLAN,
              Path(spatial.__file__), Path(conditioning_audit.__file__)]
    plan = dict(utc=now(), original_clean_only=True, feature_receipt=str(feature), prior_plan=str(probe.PLAN),
                verified_result=str(result_file), train_indices=list(selected.values()), step=10000,
                additional_policy_updates=0, source_sha256={str(f):sha(f) for f in inputs})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("TRAIN_TASKS", sorted(selected), flush=True)


def fitting(plan, prior):
    receipt = read(plan["feature_receipt"])
    expected = read(plan["verified_result"])
    rows = prior["records"]["train"]
    cache = validate.load(receipt["assets"]["train"], rows)
    x = cache["geometry"]
    geometry, mask = spatial.fields(cache, rows, x.mean(0), np.maximum(x.std(0), 1e-4))
    dense = cache["dense"].astype(np.float64)
    centre = dense[mask].mean(0)
    scale = np.maximum(dense[mask].std(0), 1e-4)
    design = np.concatenate([geometry, np.clip((dense-centre)/scale, -5, 5)], axis=-1)
    weights = spatial.weight_by_episode(cache["episode"], np.ones(len(rows)))
    target = spatial.targets(cache["labels"], mask)
    proof = []

    def solve(*args, **kwargs):
        result = conditioning_audit.solve(*args, **kwargs)
        proof.append(float(result.fun))
        return result

    previous = spatial.minimize
    spatial.minimize = solve
    try:
        coefficients = spatial.fit(design, mask, target, weights)
    finally:
        spatial.minimize = previous
    assert len(proof) == 1 and abs(proof[0] - expected["fits"][1]["objective"]) < 1e-10
    return cache, geometry@coefficients[:-probe.DIM], mask, target, centre, scale, coefficients[-probe.DIM:]


def differentiable_loss(memory, projection, base, mask, target, centre, scale, weights):
    import torch
    visual = probe.grids(memory, projection)[1].half().float()
    logits = base + ((visual-centre)/scale).clamp(-5,5) @ weights
    return -(target[mask]*logits[mask].log_softmax(dim=0)).sum()/2


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader
    from v159_carried_region_alignment.qualify import actor
    from v168_clean_object_motion_alignment.qualify import current
    from v179_dense_wrist_alignment.qualify import direct_wrist

    position = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(8)
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    assert all(sha(f)==checksum for f,checksum in plan["source_sha256"].items())
    prior = probe.checked()
    cache, prior_logits, masks, targets, centre, scale, coefficients = fitting(plan, prior)
    jid = os.environ["SLURM_JOB_ID"]
    out = BASE/f"GPU_{jid}"
    out.mkdir()
    runtime = screen.restore(out/"runtime", screen.checked())
    checkpoint = prior["checkpoint"]
    assert load(checkpoint["receipt"],runtime,read(prior["checkpoint_plan"]))["step"] == plan["step"]
    weight_sha = fingerprint(runtime.model)
    assert weight_sha == checkpoint["fingerprint"] and runtime.teacher is None
    projection = torch.randn((2048,probe.DIM),generator=torch.Generator().manual_seed(probe.SEED)).cuda()/probe.DIM**.5
    head = tuple(torch.as_tensor(v,device="cuda",dtype=torch.float32) for v in (centre,scale,coefficients))
    dataset = Windows("train")
    checked_rows = []
    for i in plan["train_indices"]:
        row = prior["records"]["train"][i]
        episode, frame, task = (row[k] for k in ("episode","frame","task"))
        seed = 213000 + 2000*episode + frame
        item = dataset.at(dict(episode_index=episode,frame=frame,task_index=task,split="train"))
        np.testing.assert_array_equal(probe.target_geometry(row,item["current"].proprio),cache["geometry"][i])
        runtime.model.eval()
        with torch.no_grad():
            memory = current(runtime,item,seed)
            assert_reader(runtime,item,seed,memory)
            observed = probe.grids(memory,projection)[1].half().cpu().numpy()
        difference = float(np.max(np.abs(observed.astype(np.float32)-cache["dense"][i])))
        assert difference < .001
        runtime.train_mode()
        native_loss, memory = actor(runtime,item,seed-100000)
        base = torch.as_tensor(prior_logits[i],device="cuda",dtype=torch.float32)
        mask = torch.as_tensor(masks[i],device="cuda")
        label = torch.as_tensor(targets[i],device="cuda",dtype=torch.float32)
        contact_loss = differentiable_loss(memory,projection,base,mask,label,*head)
        native_gradient, = torch.autograd.grad(native_loss,memory,retain_graph=True)
        applicable = [v for v in runtime.e.transformer.parameters() if v.requires_grad]
        region,*video = torch.autograd.grad(contact_loss,[memory,*applicable],allow_unused=True)
        direct_wrist(region)
        norm = sum(float(v.float().square().sum()) for v in video if v is not None)**.5
        action_norm,contact_norm = float(native_gradient.float().norm()),float(region.float().norm())
        assert np.isfinite([norm,action_norm,contact_norm]).all() and min(norm,action_norm,contact_norm)>0
        checked_rows.append(dict(episode=episode,frame=frame,task=task,native_action_gradient=action_norm,
                                video_lora_gradient=norm,contact_wrist_gradient=contact_norm,
                                cache_abs_max=difference,loss=float(contact_loss.detach())))
        print("CONTACT_LORA_GRADIENT", checked_rows[-1], flush=True)
    assert weight_sha == fingerprint(runtime.model)
    write(out/"completed.json",dict(utc=now(), job=jid, node=position["NodeList"], plan=plan["identity_sha256"],
                original_clean_only=True, actual_action_reader_verified=True, direct_wrist_only=True,
                model_unchanged=True, policy_updates=0, new_rollouts=0, verified=checked_rows))


if __name__ == "__main__":
    prepare() if sys.argv[1:]==["--prepare"] else run()
