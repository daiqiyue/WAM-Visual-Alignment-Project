"""Compare a sensor-consistent view with same-seed original clean actions."""

from collections import defaultdict
import os
from pathlib import Path
from statistics import mean
import subprocess
from unittest.mock import patch

import numpy as np

from v33.common import digest,now,sha,write
from v166_clean_object_motion_readout.probe import read,slurm_done
from v217_visual_proprio_reliability import probe

from . import project


BASE = Path(__file__).resolve().parent
LIMIT = 1.02


def allocation(torch):
    raw = subprocess.check_output(["scontrol","show","job","-o",os.environ["SLURM_JOB_ID"]],text=True)
    fields = dict(word.split("=",1) for word in raw.split() if "=" in word)
    name = torch.cuda.get_device_name().upper()
    gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    hardware = {
        ("coe-gpu","coe-ice"):("H100",70,"SCREEN_GPU.sbatch"),
        ("coc-gpu","coc-ice"):("L40S",40,"SCREEN_COC_GPU.sbatch"),
    }
    model,minimum,script = hardware[fields["Partition"],fields["QOS"]]
    assert fields["Account"]=="ece" and name.startswith("NVIDIA") and model in name and gib >= minimum
    assert torch.cuda.is_bf16_supported()
    return dict(node=fields["NodeList"],model=name,gib=gib,partition=fields["Partition"],
                qos=fields["QOS"],script=script)


def setup(out):
    job = (probe.BASE/"submission_job.txt").read_text().strip()
    slurm_done(job)
    previous = probe.checked()
    parent = probe.BASE/f"GPU_{job}"
    report_file = parent/"verified_clean_readout.json"
    finished = read(parent/"completed.json")
    assert finished["validation_sha256"]==sha(report_file) and finished["plan"]==previous["identity_sha256"]
    assert finished["original_clean_only"] and finished["model_updates"]==finished["new_rollouts"]==finished["shared_writes"]==0
    report = read(report_file)
    fit = parent/"clean_decoders.npz"
    assert report["only_original_clean_images"] and report["decoder_sha256"]==sha(fit)
    assert (report["train_episodes"],report["held_episodes"])==(308,71)
    ref = parent/"validation.npz"
    assert sha(ref)==finished["partitions"]["validation"]["sha256"]
    sources = [Path(__file__),Path(project.__file__),BASE/"SCREEN_GPU.sbatch",BASE/"SCREEN_COC_GPU.sbatch",
               probe.PLAN,parent/"completed.json",report_file,fit,ref]
    lock = dict(utc=now(),only_original_clean_data=True,
                fit_caps=dict(proposed=project.RMS_LIMIT,realized=project.REALIZED_RMS_LIMIT,
                              clean_action_ratio=LIMIT),
                preceding_readout=job,checkpoint=previous["checkpoint"]["receipt"]["sha256"],
                fit_path=str(fit),reference_features=str(ref),sources={str(p):sha(p) for p in sources},
                no_plus_training_or_selection=True)
    lock["identity_sha256"] = digest(lock)
    write(out/"plan.json",lock)
    return previous,lock


def seed(row):
    return 217_000+row["episode_index"]*4096+row["frame"]


def action_pair(agent,item,seed0,memories):
    current = item["current"]
    with (patch.object(agent,"action_conditioning_pass",return_value=(None,None)),
          patch.object(agent,"memories",return_value=memories)):
        commands = agent.predict_action(current,seed0)
    assert agent.model.action_model.routing_trace==list(range(8))*4 and agent.model.action_model._memories is None
    return commands


def losses(agent,commands,item):
    from v124_future_noise_medoid.consensus import normalized_actions

    p = normalized_actions(commands,agent.adapter.stats)
    valid = item["action_mask"][:,:6].astype(bool)
    error = np.abs(p[:,:6]-item["actions"][:,:6])
    return [float(error[valid].mean()),float(error[:4][valid[:4]].mean())]


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen as base

    device = allocation(torch)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    job = os.environ["SLURM_JOB_ID"]
    out = BASE/f"GPU_{job}"
    out.mkdir()
    prior,lock = setup(out)
    write(out/"allocation.json",device)
    projector = project.load(lock["fit_path"],"cuda")
    agent = base.restore(out/"runtime",base.checked())
    checkpoint = prior["checkpoint"]
    assert load(checkpoint["receipt"],agent,read(prior["anchor_plan"]))["step"]==10_000
    assert fingerprint(agent.model)==checkpoint["fingerprint"] and agent.teacher is None
    agent.model.eval()
    val = Windows("validation")
    by_episode = defaultdict(list)
    for row in prior["records"]["validation"]:
        by_episode[row["episode_index"]].append(row)
    assert len(by_episode)==71
    paired = []
    archived_difference = []
    with np.load(lock["reference_features"],allow_pickle=False) as archive:
        archived = archive["features"]
    assert len(archived)==284
    with torch.no_grad():
        for episode,rows in by_episode.items():
            assert [r["quarter"] for r in rows]==list(range(4))
            native_memory,samples = [],[]
            for row in rows:
                item = val.at(row)
                h,info = agent.action_conditioning_pass(item["current"],seed(row))
                assert not info["GT_future_in_condition"] and info["camera_order"]==["external","wrist"]
                memories = agent.memories(h,item["current"])
                features = project.layout(memories[0],projector.random_projection).cpu().numpy()
                comparison = np.abs(features - archived[len(archived_difference)])
                assert np.isfinite(comparison).all()
                archived_difference.append((float(comparison.mean()),float(comparison.max())))
                native_memory.append(memories)
                samples.append(item)
            for i,(row,native,item) in enumerate(zip(rows,native_memory,samples,strict=True)):
                current = item["current"]
                seed0 = seed(row)
                corrected,regular = projector(native,current.proprio)
                previous = native[0].clone()
                donor = (i+2)%4
                project.current(previous,1).copy_(project.current(native_memory[donor][0],1))
                stale = [previous,*native[1:]]
                repaired,intervention = projector(stale,current.proprio)
                original = action_pair(agent,item,seed0,native)
                updated = action_pair(agent,item,seed0,corrected)
                former = action_pair(agent,item,seed0,stale)
                latter = action_pair(agent,item,seed0,repaired)
                if not paired:
                    assert np.array_equal(original,agent.predict_action(current,seed0))
                    sample_reader = project.Readout(agent,projector)
                    with patch.object(agent,"memories",sample_reader):
                        assert np.array_equal(updated,agent.predict_action(current,seed0))
                if not regular["executed"]:
                    assert np.array_equal(original,updated)
                if not intervention["executed"]:
                    assert np.array_equal(former,latter)
                compare = dict(native=original,projected=updated,stale=former,stale_projected=latter)
                paired.append(dict(episode=episode,frame=row["frame"],key=item["key"],donor_frame=rows[donor]["frame"],
                                   regular=regular,diagnostic=intervention,
                                   action_mae={k:losses(agent,v,item) for k,v in compare.items()},
                                   action_changed=not np.array_equal(original,updated),
                                   stale_action_changed=not np.array_equal(former,latter)))
            if len(paired)%40==0:
                print("PROPRIO_ACTION_VALIDATION",len(paired),flush=True)
    assert fingerprint(agent.model)==checkpoint["fingerprint"] and agent.teacher is None
    assert len(paired)==284 and val.coverage_report()["unique_episodes"]==71
    modes = ("native","projected","stale","stale_projected")
    metrics = {mode:[mean(r["action_mae"][mode][i] for r in paired) for i in range(2)] for mode in modes}
    actual = sum(r["action_changed"] for r in paired)
    diagnostic = sum(r["stale_action_changed"] for r in paired)
    gate = (all(b<=LIMIT*a for a,b in zip(metrics["native"],metrics["projected"]))
            and diagnostic>0 and metrics["stale_projected"][1]<=metrics["stale"][1])
    reference_drift = dict(mean_absolute=mean(row[0] for row in archived_difference),
                           maximum_absolute=max(row[1] for row in archived_difference))
    write(out/"completed.json",dict(utc=now(),job=job,node=device["node"],allocation=device,plan=lock["identity_sha256"],
          original_clean_only=True,draws_unchanged=True,checkpoint_unchanged=True,only_first_memory_modified=True,
          metrics_order=["full_eight_continuous_mae","first_four_continuous_mae"],metrics=metrics,
          actual_clean_actions_changed=actual,diagnostic_stale_actions_changed=diagnostic,
          eligible_for_direct_plus=gate,model_updates=0,shared_writes=0,new_rollouts=0,
          reference_feature_drift=reference_drift,peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
          rows=paired))
    print(metrics,actual,diagnostic,gate,flush=True)


if __name__=="__main__":
    run()
