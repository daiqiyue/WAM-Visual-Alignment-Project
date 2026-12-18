"""Read actual first-layer wrist memory from both original observations independently."""

import os
import numpy as np

from v33.common import allocation, digest, now, sha, write
from .prepare import BASE, read


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader
    from v166_clean_object_motion_readout.probe import slurm_done
    from v204_local_foreground_alignment.data import DIM, SEED, SHIFT
    from v217_visual_proprio_reliability import probe as parent
    from v228_action_metric_depth.qualify import features

    lock = read(BASE / "readout_submission.json")
    plan_path = BASE / "plan.json"
    plan = read(plan_path)
    assert plan["identity_sha256"] == lock["plan"] == digest({k:v for k,v in plan.items() if k != "identity_sha256"})
    assert plan["original_clean_only"] and plan["existing_actual_frames"]
    assert all(sha(p) == h for p,h in {**plan["source_sha256"], **lock["sources"]}.items())
    slurm_done(lock["source_job"])
    job = os.environ["SLURM_JOB_ID"]
    assert job == lock["job"]
    device = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    out = BASE / f"GPU_{job}"
    out.mkdir()
    runtime = screen.restore(out/"runtime", screen.checked())
    anchor = parent.checked()
    point = anchor["checkpoint"]
    assert load(point["receipt"],runtime,read(anchor["anchor_plan"]))["step"] == 10000
    assert fingerprint(runtime.model) == point["fingerprint"] and runtime.teacher is None
    runtime.model.eval()
    project = torch.randn((2048,DIM), generator=torch.Generator().manual_seed(SEED)).cuda()/DIM**.5
    receipts = {}
    with torch.no_grad():
        for split, rows in plan["rows"].items():
            dataset = Windows(split)
            values, episodes, keys = [], [], []
            verified_reader = False
            for idx,r in enumerate(rows):
                grids = []
                for field in ("previous_frame", "current_frame"):
                    w = dict(episode_index=r["episode"], task_index=r["task"], frame=r[field], split=split)
                    item = dataset.at(w)
                    assert item["split"]==split
                    seed = 176000 + 10000*w["episode_index"] + w["frame"]
                    obs = item["current"]
                    hidden, info = runtime.action_conditioning_pass(obs, seed)
                    assert not info["GT_future_in_condition"] and info["camera_order"] == ["external","wrist"]
                    memory = runtime.memories(hidden, obs)[0]
                    if not verified_reader:
                        assert_reader(runtime,item,seed,memory)
                        verified_reader = True
                    grids.append(features(memory, project)[1])
                previous,current = grids
                shifted = current.reshape(14,14,DIM).roll(SHIFT,dims=(0,1)).reshape_as(current)
                for tile in r["tiles"]:
                    q,p,n = (tile[key] for key in ("current","old_positive","old_hard_negative"))
                    values.append(torch.stack((current[q],previous[p],previous[n],shifted[q])).cpu().numpy())
                    episodes.append(r["episode"])
                    keys.append([r["episode"], r["previous_frame"], r["current_frame"], q, p, n])
                if (idx+1)%40==0:
                    print("METRIC_OBJECT_VIEW_WINDOWS",split,idx+1,flush=True)
            packet = out / f"{split}.npz"
            np.savez_compressed(packet, descriptors=np.asarray(values), episodes=np.asarray(episodes), keys=np.asarray(keys))
            assert len(keys) == plan["coverage"][split]["tile_pairs"]
            receipts[split] = dict(sha256=sha(packet), path=str(packet), rows=len(keys))
    assert fingerprint(runtime.model) == point["fingerprint"]
    write(out/"completed.json",dict(utc=now(),job=job,node=device["NodeList"],plan=plan["identity_sha256"],
          checkpoint=point["receipt"]["sha256"],weights_unchanged=True,new_rollouts=0,new_training_updates=0,
          only_original_clean_rgb=True,actual_native_reader_checked=True,artifacts=receipts))


if __name__ == "__main__":
    run()
