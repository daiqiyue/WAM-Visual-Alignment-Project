"""Test action sensitivity and auxiliary gradients across the corrected clean task coverage."""

import os
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from v6.data import Windows
from v33.common import digest, now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v124_future_noise_medoid import screen as native
from v166_clean_object_motion_readout.probe import slurm_done
from v217_visual_proprio_reliability import probe as parent
from v217_visual_proprio_reliability.static_context_screen import replace_values
from v217_visual_proprio_reliability.static_work_surface_multi_reader import replace_all_values
from v217_visual_proprio_reliability.surface_velocity import decoder_velocity
from v217_visual_proprio_reliability.surface_velocity_qualification import group_norm
from v218_proprio_memory_projection.screen import action_pair, allocation, losses
from v221_surface_consistency.all_reader_probe import all_reader_consistency
from v222_clean_surface_coverage.coverage import BASE, PLAN, read


def selected(rows, split, cap):
    assert all(r["split"] == split for r in rows)
    result = []
    for task in range(10):
        pool = [row for row in rows if row["task"] == task]
        episodes, cameras = set(), Counter()
        for _ in range(cap):
            eligible = [row for row in pool if row["episode"] not in episodes]
            if not eligible:
                break
            row = min(eligible, key=lambda r: (cameras[r["view"]], digest([222,r["episode"],r["frame"],r["view"]])))
            result.append(row)
            episodes.add(row["episode"])
            cameras[row["view"]] += 1
    assert len(result) == len({r["episode"] for r in result})
    return result


def prepare(runtime, data, row, seed):
    item = data.at(dict(episode_index=row["episode"], frame=row["frame"], task_index=row["task"], split=data.split))
    hidden, meta = runtime.action_conditioning_pass(item["current"], seed)
    assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external", "wrist"]
    chosen = torch.zeros(784, dtype=torch.bool, device="cuda")
    control = torch.zeros_like(chosen)
    chosen[row["work_surface"]] = True
    control[row["equal_size_control"]] = True
    assert chosen.sum() == control.sum() and not (chosen & control).any()
    return runtime.memories(hidden,item["current"]), item, chosen, control


@torch.no_grad()
def held(runtime, data, rows):
    runtime.model.eval()
    out = []
    for i, row in enumerate(rows):
        memory, item, mask, control = prepare(runtime, data, row, 222000+i)
        seed = 225000+i
        state = (torch.get_rng_state(), torch.cuda.get_rng_state())
        nominal = action_pair(runtime, item, seed, memory)
        arms = {"native": dict(mae=losses(runtime, nominal, item)[0])}
        for name, hook, indices in (("first_surface",replace_values,mask), ("all_surface",replace_all_values,mask),
                                    ("all_control",replace_all_values,control)):
            with hook(runtime, indices) as edited:
                action = action_pair(runtime, item, seed, memory)
            assert len(edited) == 4 and any(edited)
            arms[name] = dict(mae=losses(runtime,action,item)[0],
                              first_four_xyz_rms=float(np.sqrt(np.mean((action[:4,:3]-nominal[:4,:3])**2))),
                              gripper_changes=int((action[:,6]!=nominal[:,6]).sum()))
        assert np.array_equal(action_pair(runtime,item,seed,memory),nominal)
        assert torch.equal(state[0],torch.get_rng_state()) and torch.equal(state[1],torch.cuda.get_rng_state())
        out.append(dict(example=row, arms=arms))
    return out


def gradients(runtime,data,rows):
    runtime.train_mode()
    parameters = [p for p in runtime.e.transformer.parameters() if p.requires_grad]
    out = []
    for i,row in enumerate(rows):
        memory, item, mask, _ = prepare(runtime,data,row,235000+i)
        seed = 236000+i
        fm, _, _ = decoder_velocity(runtime,memory,item,seed)
        primary = torch.autograd.grad(fm,parameters,retain_graph=True,allow_unused=True)
        aux = all_reader_consistency(runtime,memory,item,seed,mask)
        gradients = torch.autograd.grad(aux,[*memory,*parameters],allow_unused=True)
        assert all(g is not None and not g[:,~mask].any() for g in gradients[:8])
        extra = gradients[8:]
        normal, additional = group_norm(primary), group_norm(extra)
        dot = sum(float((a.float()*b.float()).sum()) for a,b in zip(primary,extra,strict=True) if a is not None and b is not None)
        assert additional > 0 and normal > 0
        cosine = dot/(normal*additional)
        assert np.isfinite(cosine) and abs(cosine) <= 1.00001
        out.append(dict(example=row, primary=normal, auxiliary=additional, ratio=additional/normal, cosine=cosine))
    return out


def run():
    device = allocation(torch)
    assert "H100" in device["model"]
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    receipt = read(BASE/"probe_submission.json")
    assert receipt["job"] == os.environ["SLURM_JOB_ID"]
    assert all(sha(path)==h for path,h in receipt["sources"].items())
    slurm_done(receipt["label_audit"])
    fixed = read(PLAN)
    label = read(BASE/"verified.json")
    assert label["plan"] == fixed["identity_sha256"] and label["original_clean_only"]
    assert label["identity_sha256"] == digest({k:v for k,v in label.items() if k!="identity_sha256"})
    train = selected(label["eligible_masks"]["train"],"train",2)
    validation = selected(label["eligible_masks"]["validation"],"validation",6)
    assert train and validation and not {r["episode"] for r in train} & {r["episode"] for r in validation}
    out = BASE/f"PROBE_{receipt['job']}"
    out.mkdir()
    write(out/"selected.json",dict(train=train,independent_validation=validation,label=label["identity_sha256"]))
    reference = parent.checked()
    base = reference["checkpoint"]
    run = native.restore(out/"runtime",native.checked())
    assert load(base["receipt"],run,read(reference["anchor_plan"]))["step"] == 10000
    assert fingerprint(run.model)==base["fingerprint"] and run.teacher is None
    checks = held(run, Windows("validation"), validation)
    measures = gradients(run, Windows("train"), train)
    assert fingerprint(run.model)==base["fingerprint"] and run.teacher is None
    metrics = {name:mean(r["arms"][name]["mae"] for r in checks) for name in checks[0]["arms"]}
    write(out/"completed.json",dict(utc=now(),job=receipt["job"],device=device,validation=checks,gradient=measures,
        checkpoint=base["receipt"]["sha256"],validation_mae=metrics,median_gradient_ratio=median(r["ratio"] for r in measures),
        median_gradient_cosine=median(r["cosine"] for r in measures),policy_updates=0,new_rollouts=0,shared_writes=0))
    print("ORIGINAL_CLEAN_SURFACE_PROBE",len(checks),len(measures),metrics,flush=True)


if __name__ == "__main__":
    run()
