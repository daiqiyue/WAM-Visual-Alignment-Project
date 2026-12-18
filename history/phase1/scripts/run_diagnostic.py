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


def prediction(adapter, case, out, leakage):
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from wrappers.models import CurrentObservation

    out.mkdir(parents=True, exist_ok=True)
    # Explicit allowlist: no reference, future actions/proprio or training dictionary.
    current = CurrentObservation(image=np.array(Image.open(ROOT/case["cameras"]["image"]).convert("RGB")), wrist_image=np.array(Image.open(ROOT/case["cameras"]["wrist_image"]).convert("RGB")), proprio=np.array(case["proprio"],dtype=np.float32),instruction=case["instruction"])
    Image.fromarray(np.concatenate([current.image,current.wrist_image],axis=1)).save(out/"current.png")
    meta = {"case_id": case["case_id"], "model": adapter.name,"status":"running", "input_source":case, "sampling_steps":adapter.steps,"cfg":adapter.cfg,"generation_seed":case["generation_seed"],"action_conditioned":adapter.action_conditioned,"frame_time_s":[i/20 for i in adapter.frame_indices],"known_condition_frames":[0],"reference_used_for_generation":False,"hostname":socket.gethostname(),"slurm_job_id":os.environ["SLURM_JOB_ID"],"review_status":"pending","exceptions":[]}
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            reconstruction = adapter.reconstruct(current)
        Image.fromarray(reconstruction[0]).save(out/"reconstruction.png")
        meta["reconstruction_status"] = "completed; current-frame VAE encode/decode only"
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            generated=adapter.generate(current,case["generation_seed"])
        torch.cuda.synchronize()
        meta["generation_seconds"]=time.perf_counter()-start
        meta["peak_allocated_vram_bytes"]=torch.cuda.max_memory_allocated()
        meta["peak_reserved_vram_bytes"]=torch.cuda.max_memory_reserved()
        if len(generated)!=len(adapter.frame_indices):
            raise RuntimeError("Generated frame count differs from native temporal configuration")
        meta["native_resolution_hw"]=list(generated.shape[1:3])
        np.savez_compressed(out/"raw_prediction.npz",frames=generated)
        mp4(out/"predicted_future.mp4",generated[1:],adapter.fps)
        # Reference loaded only AFTER generation; it can never enter CurrentObservation.
        with np.load(ROOT/case["reference"]["artifact"]) as reference:
            reference_frames=np.concatenate([reference["image"],reference["wrist_image"]],axis=2)
        selected=reference_frames[adapter.frame_indices]
        mp4(out/"reference_future.mp4",selected[1:],adapter.fps)
        native_h,native_w=generated.shape[1:3]
        resize=lambda x:np.array(Image.fromarray(x).resize((448,224),Image.Resampling.BILINEAR))
        compare=[np.concatenate([resize(p),resize(r)],axis=1) for p,r in zip(generated[1:],selected[1:])]
        mp4(out/"comparison.mp4",compare,adapter.fps)
        sheet=Image.new("RGB",(448*min(5,len(generated)),2*250),"white")
        draw=ImageDraw.Draw(sheet)
        for column,index in enumerate(np.linspace(0,len(generated)-1,min(5,len(generated)),dtype=int)):
            sheet.paste(Image.fromarray(resize(generated[index])),(448*column,26))
            sheet.paste(Image.fromarray(resize(selected[index])),(448*column,276))
            draw.text((448*column+4,4),f"prediction {adapter.frame_indices[index]/20:.2f}s",fill="black")
            draw.text((448*column+4,254),"recorded demonstration",fill="black")
        sheet.save(out/"contact_sheet.png")
        # Descriptive metrics, exclude condition frame. No claim of unique action-free GT.
        p=np.stack([resize(x) for x in generated[1:]]).astype(np.float32)/255
        r=np.stack([resize(x) for x in selected[1:]]).astype(np.float32)/255
        baseline=np.repeat(resize(np.concatenate([current.image,current.wrist_image],axis=1))[None],len(p),axis=0).astype(np.float32)/255
        meta["descriptive_metrics"]={"reference_mae":float(np.abs(p-r).mean()),"repeat_current_reference_mae":float(np.abs(baseline-r).mean()),"prediction_current_mae":float(np.abs(p-baseline).mean()),"limitation":"recorded no-noop frame time; no supplied future actions; pixel match is descriptive only"}
        if leakage:
            alternate_reference=255-reference_frames
            if np.array_equal(reference_frames,alternate_reference):
                raise RuntimeError("Invalid leakage control")
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                repeated=adapter.generate(current,case["generation_seed"])
            meta["leakage_check"]={"passed":bool(np.array_equal(generated,repeated)),"test":"fixed current observation and generation seed; evaluation reference replaced by inverted RGB after first generation", "original_sha256":hashlib.sha256(generated.tobytes()).hexdigest(),"repeated_sha256":hashlib.sha256(repeated.tobytes()).hexdigest()}
            if not meta["leakage_check"]["passed"]:
                raise RuntimeError("Leakage/determinism control failed")
        meta["status"]="completed"
    except Exception:
        meta["status"]="failed"
        meta["exceptions"].append(traceback.format_exc())
        raise
    finally:
        save_json(out/"metadata.json",meta)
    return meta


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


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=["lightwam","dit4dit"],required=True)
    p.add_argument("--stage",choices=["smoke","pilot","preview"],default="smoke")
    p.add_argument("--cases-per-task",type=int,default=3)
    p.add_argument("--mode",choices=["both","prediction","rollout"],default="both")
    args=p.parse_args()
    output=ROOT/"outputs"/args.stage/args.model
    output.mkdir(parents=True,exist_ok=True)
    status={"status":"loading","model":args.model,"slurm_job_id":os.environ.get("SLURM_JOB_ID"),"exceptions":[]}
    snapshot=ROOT/"evidence/code_snapshots"/str(os.environ.get("SLURM_JOB_ID","unknown"))/args.model
    snapshot.mkdir(parents=True,exist_ok=True)
    hashes={}
    for source in [Path(__file__),ROOT/"wrappers/models.py"]:
        content=source.read_bytes()
        (snapshot/source.name).write_bytes(content)
        hashes[source.name]=hashlib.sha256(content).hexdigest()
    status["code_sha256"]=hashes
    status["arguments"]=vars(args)
    save_json(output/"run_status.json",status)
    try:
        from wrappers.models import LightWAM,DiT4DiT
        import torch
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        adapter=(LightWAM if args.model=="lightwam" else DiT4DiT)(output)
        status["load_seconds"]=time.perf_counter()-start
        status["load_peak_allocated_vram_bytes"]=torch.cuda.max_memory_allocated()
        status["load_peak_reserved_vram_bytes"]=torch.cuda.max_memory_reserved()
        status["status"]="loaded"
        cases=[json.loads(s) for s in (ROOT/"cases.jsonl").read_text().splitlines()]
        if args.stage=="smoke":
            selected=cases[:1]
        elif args.stage=="preview":
            # Fixed before preview generation: mug, basket, drawer tasks, case 0.
            selected=[c for c in cases if c["case_id"] in {"task00_case0","task04_case0","task08_case0"}]
        else:
            selected=[c for c in cases if int(c["case_id"][-1])<args.cases_per_task]
        for case in selected:
            if args.mode!="rollout":
                prediction(adapter,case,output/case["case_id"],args.stage in ("smoke","preview"))
        if args.mode!="prediction":
            rollout_cases=selected[:1] if args.stage=="smoke" else [c for c in selected if c["case_id"].endswith("case0")]
            for case in rollout_cases:
                rollout_output=output/("rollout_"+case["case_id"])
                try:
                    rollout(adapter,case["instruction"],rollout_output)
                except Exception:
                    if not (rollout_output/"metadata.json").exists():
                        rollout_output.mkdir(parents=True,exist_ok=True)
                        save_json(rollout_output/"metadata.json",{"model":args.model,"status":"failed","instruction":case["instruction"],"success":None,"termination_reason":"initialization_exception","exceptions":[traceback.format_exc()]})
                    raise
        status["status"]="completed"
    except Exception:
        status["status"]="failed"
        status["exceptions"].append(traceback.format_exc())
        raise
    finally:
        save_json(output/"run_status.json",status)


if __name__=="__main__":
    main()
