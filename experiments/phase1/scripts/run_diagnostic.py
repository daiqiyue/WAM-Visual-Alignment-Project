#!/usr/bin/env python3
"""Run real future prediction, leakage check and original-policy simulator rollout."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n")


def mp4(path, frames, fps):
    import imageio.v2 as imageio
    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)


def rollout(adapter, instruction, out, initialization_seed=7, init_state_id=0, record_video=True):
    import numpy as np
    import torch
    from PIL import Image
    from wrappers.models import CurrentObservation

    out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(ROOT/"vendor/LIBERO"))
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    suite=benchmark.get_benchmark_dict()["libero_10"]()
    task_id=next(i for i in range(suite.n_tasks) if suite.get_task(i).language.lower().strip()==instruction.lower().strip())
    task=suite.get_task(task_id)
    meta={"model":adapter.name,"status":"running","suite":"libero_10","task_id":task_id,"instruction":instruction,"initialization_seed":initialization_seed,"init_state_id":init_state_id,"replan_steps":adapter.replan_steps,"success":None,"termination_reason":None,"steps":0,"video_kind":"actual simulator observations, no generated frames","versions":{k:importlib.metadata.version(k) for k in ("mujoco","robosuite")},"exceptions":[]}
    env=None
    frames=[]
    actions=[]
    start=time.perf_counter()
    np.random.seed(initialization_seed)
    torch.manual_seed(initialization_seed)
    torch.cuda.manual_seed_all(initialization_seed)
    torch.cuda.reset_peak_memory_stats()
    try:
        env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path("bddl_files"))/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
        env.seed(initialization_seed)
        env.reset()
        # Official pinned LIBERO init files are legacy NumPy pickles, not torch weights.
        init_file=Path(get_libero_path("init_states"))/task.problem_folder/task.init_states_file
        initial_states=torch.load(init_file,map_location="cpu",weights_only=False)
        meta["init_state_source"]=str(init_file)
        assert 0<=init_state_id<len(initial_states)
        obs=env.set_init_state(initial_states[init_state_id])
        wait=30 if adapter.name=="lightwam" else 10
        for _ in range(wait):
            obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        np.save(out/"initial_sim_state.npy",env.sim.get_state().flatten())
        chunk=None
        max_steps=700 if adapter.name=="lightwam" else 520
        for step in range(max_steps):
            # Both official evaluators rotate simulator images by 180 degrees.
            image=np.ascontiguousarray(obs["agentview_image"][::-1,::-1])
            wrist=np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1,::-1])
            frames.append(np.concatenate([image,wrist],axis=1))
            if step%adapter.replan_steps==0:
                state=np.concatenate([obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"]),obs["robot0_gripper_qpos"]]).astype(np.float32)
                current=CurrentObservation(image,wrist,state,instruction)
                chunk=adapter.action(current,initialization_seed)
            action=np.array(chunk[step%adapter.replan_steps],copy=True)
            if adapter.name=="lightwam":
                # Official evaluator: [0,1] open semantic -> simulator sign.
                action[6]=float(np.sign(-(action[6]*2-1)))
            else:
                action[6]=1 if action[6]<0.5 else -1
            obs,reward,done,info=env.step(action.tolist())
            actions.append(action)
            meta["steps"]=step+1
            success=bool(env.check_success())
            if done or success:
                meta.update(success=success,termination_reason="simulator_success" if success else "simulator_done")
                break
        else:
            meta.update(success=False,termination_reason=f"{max_steps}_step_limit")
        meta["status"]="completed"
    except Exception:
        meta.update(status="failed",termination_reason="exception")
        meta["exceptions"].append(traceback.format_exc())
        raise
    finally:
        meta["elapsed_seconds"]=time.perf_counter()-start
        meta["peak_allocated_vram_bytes"]=torch.cuda.max_memory_allocated()
        meta["peak_reserved_vram_bytes"]=torch.cuda.max_memory_reserved()
        save_json(out/"metadata.json",meta)
        np.save(out/"actions.npy",np.asarray(actions))
        if frames and (record_video or meta.get('success') is False):
            mp4(out/"simulator_rollout.mp4",frames,20)
        if env is not None:
            env.close()
    return meta


