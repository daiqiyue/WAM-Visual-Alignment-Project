"""Measure a matched all-reader consistency gradient without updating a policy."""

from contextlib import ExitStack
import os
from pathlib import Path
from statistics import median

import numpy as np
import torch

from v6.data import Windows
from v33.common import digest, now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v124_future_noise_medoid import screen as native
from v126_future_noise_consistency.qualify import consistency_loss
from v166_clean_object_motion_readout.probe import read, slurm_done
from v217_visual_proprio_reliability import probe
from v217_visual_proprio_reliability.static_context_screen import values_to_mean
from v217_visual_proprio_reliability.surface_velocity import decoder_velocity
from v217_visual_proprio_reliability.surface_velocity_qualification import BASE as SINGLE, admitted_labels, group_norm
from v218_proprio_memory_projection.screen import allocation


BASE = Path(__file__).resolve().parent / "reader_probe"
PLAN = BASE/"plan.json"


def all_reader_consistency(runtime, memories, item, seed, mask):
    assert len(memories) == 8 and mask.shape == (784,) and mask.dtype == torch.bool
    with torch.no_grad():
        _, nominal, noise = decoder_velocity(runtime, memories, item, seed)
    group = [torch.where(mask[None,:,None], m, m.detach()) for m in memories]
    recorded = []

    def edited(result, index):
        recorded.append(index)
        return values_to_mean(result, mask)

    with ExitStack() as stack:
        model = runtime.model.action_model.native.model
        for i in range(8):
            attention = model.transformer_blocks[2*i].attn1
            assert attention.processor.__class__.__name__ == "AttnProcessor2_0" and not attention.norm_cross
            stack.callback(attention.to_k.register_forward_hook(lambda _m,_a,t: t.detach()).remove)
            stack.callback(attention.to_v.register_forward_hook(lambda _m,_a,t,idx=i: edited(t,idx)).remove)
        _, target, shifted_noise = decoder_velocity(runtime, group, item, seed)
    assert recorded == list(range(8)) and all(torch.equal(a,b) for a,b in zip(noise,shifted_noise,strict=True))
    assert not nominal.requires_grad and target.requires_grad
    action_mask = torch.as_tensor(item["action_mask"], device=mask.device, dtype=torch.float32)[None]
    return consistency_loss(target,nominal,action_mask)


def run():
    state = allocation(torch)
    assert "H100" in state["model"]
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    settings = read(PLAN)
    lock = settings["identity_sha256"]
    assert lock == digest({key:value for key,value in settings.items() if key != "identity_sha256"})
    assert all(sha(path)==value for path,value in settings["sources"].items())
    slurm_done(settings["single_job"])
    record = read(SINGLE/f"GPU_{settings['single_job']}"/"completed.json")
    old = read(SINGLE/"plan.json")
    assert record["plan"] == old["identity_sha256"]
    rows, evidence = admitted_labels()
    assert evidence == old["label_receipts"]
    job = os.environ["SLURM_JOB_ID"]
    output = BASE/f"GPU_{job}"
    output.mkdir()
    rt = native.restore(output/"runtime",native.checked())
    p = probe.checked()
    cp = p["checkpoint"]
    assert load(cp["receipt"],rt,read(p["anchor_plan"]))["step"] == 10000 and rt.teacher is None
    assert fingerprint(rt.model)==cp["fingerprint"]
    data = Windows("train")
    video = [param for param in rt.e.transformer.parameters() if param.requires_grad]
    report = []
    for idx, (key, first) in enumerate(zip(old["keys"],record["rows"],strict=True)):
        example, (chosen,_) = rows[tuple(key)]
        assert example["split"] == "train" and [example[k] for k in ("episode","frame","view")] == key
        item = data.at(dict(episode_index=example["episode"],frame=example["frame"],task_index=example["task"],split="train"))
        rt.train_mode()
        features, meta = rt.action_conditioning_pass(item["current"], 220300+idx)
        assert not meta["GT_future_in_condition"]
        memory = rt.memories(features,item["current"])
        mask = torch.as_tensor(chosen,dtype=torch.bool,device="cuda")
        fm, _, _ = decoder_velocity(rt,memory,item,510220+idx)
        native_norm = group_norm(torch.autograd.grad(fm,video,allow_unused=True,retain_graph=True))
        assert float(fm.detach()) == first["native_fm"] and native_norm == first["native_to_video_lora"]
        aux = all_reader_consistency(rt,memory,item,510220+idx,mask)
        route = torch.autograd.grad(aux,[*memory,*video],allow_unused=True)
        assert all(g is not None and not g[:,~mask].any() for g in route[:8])
        magnitudes = [group_norm([g]) for g in route[:8]]
        total = group_norm(route[8:])
        assert np.isfinite(total) and np.isfinite(magnitudes).all() and torch.isfinite(aux)
        report.append(dict(example,native=native_norm,first=first["auxiliary_to_video_lora"],all_readers=total,
                           direct_reader_gradients=magnitudes,all_reader_loss=float(aux.detach())))
        print("MATCHED_ALL_SURFACE_GRADIENT", key, native_norm, first["auxiliary_to_video_lora"], total, flush=True)
    assert fingerprint(rt.model)==cp["fingerprint"] and rt.teacher is None
    write(output/"completed.json",dict(utc=now(), job=job, plan=lock, rows=report,
          first_ratio=median(r["first"]/r["native"] for r in report),
          all_readers_ratio=median(r["all_readers"]/r["native"] for r in report),
          actual_same_native_action_loss_and_gradient=True, new_updates=0, new_rollouts=0, shared_writes=0))


if __name__ == "__main__":
    run()
