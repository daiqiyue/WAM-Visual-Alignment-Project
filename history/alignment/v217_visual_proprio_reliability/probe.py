"""Calibrate current camera memories against observed robot state on original demonstrations."""

import os
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from v33.common import ROOT,allocation,digest,now,sha,write


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
SPLIT = ROOT/"dataset_split_v3.json"
ANCHOR = ROOT/"alignment/v184_query_free_wrist_policy/production"
DIM = 32
TILES = (3,4,3,4)


def read(path):
    import json
    return json.loads(Path(path).read_text())


def windows(source):
    result = {}
    for name in ("train","validation"):
        chosen = []
        for ep in sorted(source["episodes"],key=lambda r:r["episode_index"]):
            if ep["split"] != name or ep["length"] < 9:
                continue
            size = ep["length"]
            # Identical fixed temporal quartiles in both splits. No motion or
            # score is used to select trajectories or validation timepoints.
            for part in range(4):
                lo,hi = (size*part)//4,(size*(part+1))//4
                t = lo+int(digest(["v217",ep["episode_index"],part])[:16],16)%(hi-lo)
                chosen.append(dict(episode_index=ep["episode_index"],frame=t,task_index=ep["task_index"],split=name,
                                   quarter=part,time_fraction=t/(size-1)))
        result[name] = chosen
    assert all(len({r["episode_index"] for r in result[name]})==n for name,n in (("train",308),("validation",71)))
    assert all(set(Counter(r["episode_index"] for r in rows).values())=={4} for rows in result.values())
    assert not {r["episode_index"] for r in result["train"]}&{r["episode_index"] for r in result["validation"]}
    return result


def prepare():
    assert not PLAN.exists()
    source = ANCHOR/"GPU_7205171"/"completed.json"
    receipt = read(source)
    assert receipt["original_clean_only"] and receipt["no_teacher_in_policy"]
    checkpoint = receipt["point"]
    assert checkpoint["step"]==10_000 and checkpoint["full_restore_exact"]
    refs = [Path(__file__),BASE/"fit.py",BASE/"PROBE_GPU.sbatch",SPLIT,source,ANCHOR/"plan.json",
            ROOT/"phase1/scripts/run_diagnostic.py"]
    p = dict(utc=now(),original_clean_only=True,records=windows(read(SPLIT)),checkpoint=checkpoint,
             anchor_plan=str(ANCHOR/"plan.json"),sources={str(f):sha(f) for f in refs},width=DIM,
             targets=["eef_x","eef_y","eef_z","finger_aperture"],
             eligibility_data="original training and held-out clean demonstrations",
             model_updates=0,shared_storage_reservation=0)
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print({k:(len(v),len({r["episode_index"] for r in v})) for k,v in p["records"].items()},flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["original_clean_only"] and all(sha(path)==h for path,h in p["sources"].items())
    assert p["records"]==windows(read(SPLIT))
    return p


def layout(memory,projection):
    """Return view-specific spatial blocks of the real current memory."""
    import torch
    from torch.nn import functional as F

    assert memory.shape==(1,784,2048)
    video = memory.reshape(2,14,2,14,2048)[0].permute(1,0,2,3).float()
    feat = F.layer_norm(video,(2048,)) @ projection
    chunks = torch.split(feat,TILES,dim=1)
    return torch.stack([part.mean((1,2)) for row in chunks for part in torch.split(row,TILES,dim=2)],dim=1).flatten(1)


def targets(proprio):
    p = np.asarray(proprio,dtype=np.float32)
    assert p.shape==(8,) and np.isfinite(p).all()
    opening = p[6]-p[7]
    assert -0.005<=opening<=0.15, (p[6],p[7],opening)
    return np.r_[p[:3],opening]


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader
    from .fit import audit_and_fit

    device = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = checked()
    job = os.environ["SLURM_JOB_ID"]
    out = BASE/f"GPU_{job}"
    out.mkdir()
    agent = screen.restore(out/"runtime",screen.checked())
    base = plan["checkpoint"]
    assert load(base["receipt"],agent,read(plan["anchor_plan"]))["step"]==base["step"]
    assert fingerprint(agent.model)==base["fingerprint"] and agent.teacher is None
    agent.model.eval()
    project = torch.randn((2048,DIM),generator=torch.Generator().manual_seed(21702)).cuda()/DIM**.5
    evidence = {}
    with torch.no_grad():
        for split,records in plan["records"].items():
            data = Windows(split)
            features, labels = [], []
            for i,row in enumerate(records):
                sample = data.at(row)
                current = sample["current"]
                seed = 217_000+row["episode_index"]*4096+row["frame"]
                hidden,meta = agent.action_conditioning_pass(current,seed)
                assert not meta["GT_future_in_condition"] and meta["camera_order"]==["external","wrist"]
                memory = agent.memories(hidden,current)[0]
                if i==0:
                    assert_reader(agent,sample,seed,memory)
                features.append(layout(memory,project).cpu().numpy())
                labels.append(targets(current.proprio))
                if (i+1)%100==0:
                    print("CLEAN_STATE_FEATURES",split,i+1,flush=True)
            dest = out/f"{split}.npz"
            np.savez_compressed(dest,features=np.asarray(features),state=np.asarray(labels))
            evidence[split] = dict(path=str(dest),sha256=sha(dest),samples=len(records),
                                   episodes=data.coverage_report()["unique_episodes"])
    assert fingerprint(agent.model)==base["fingerprint"] and agent.teacher is None
    audit_and_fit(plan,evidence,out)
    write(out/"completed.json",dict(utc=now(),job=job,node=device["NodeList"],plan=plan["identity_sha256"],
          partitions=evidence,validation_sha256=sha(out/"verified_clean_readout.json"),original_clean_only=True,
          model_updates=0,new_rollouts=0,shared_writes=0))


if __name__=="__main__":
    prepare() if sys.argv[1:]==["--prepare"] else run()
