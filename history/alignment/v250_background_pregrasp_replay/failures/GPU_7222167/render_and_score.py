"""Render identical archived pregrasp states under clean and Plus backgrounds."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v33.evaluate import array_hash
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import predict
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import measure, recover_and_compare as clean_fits
from v249_background_target_localization import diagnose as starts
from . import snapshots


BASE = snapshots.BASE
PLAN = BASE / "render_plan.json"


def freeze():
    held, probes = snapshots.checked(), starts.checked()
    assert not PLAN.exists() and held["matched_pairs"] == probes["pairs"]
    files = (Path(__file__), BASE/"RENDER_GPU.sbatch", BASE/"AUDIT_CPU.sbatch", BASE/"audit.py", snapshots.PLAN, starts.PLAN)
    p = dict(utc=now(), snapshot_plan=held["identity_sha256"], clean_probes=probes["identity_sha256"],
             two_fixed_contact_leads=list(snapshots.LEADS), cases_by_background=held["matched_pairs"],
             only_clean_fit=True, no_policy_updates=True, ephemeral_rgb_only=True,
             invariant_guards="canonical t0 RGB, exact restored physics, paired proprio, camera poses and target silhouette",
             sources={str(f):sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print(p["identity_sha256"],flush=True)


def inputs(job):
    p, fixed, probe = read(PLAN), snapshots.checked(), starts.checked()
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items()) and p["only_clean_fit"] and p["ephemeral_rgb_only"]
    assert p["snapshot_plan"] == fixed["identity_sha256"] and p["clean_probes"] == probe["identity_sha256"]
    slurm_done(job)
    path = BASE / f"CPU_{job}" / "completed.json"
    receipt = read(path)
    assert receipt["plan"] == fixed["identity_sha256"] and set(receipt["rows"]) == set(fixed["episodes"])
    assert receipt["new_scored_rollouts"]==0 and not receipt["images_saved"] and not receipt["policy_inference"]
    assert sha(receipt["snapshot_file"]) == receipt["snapshot_sha256"]
    return p, fixed, probe, receipt


def target_observation(env, obs, selected, current_instruction):
    from mujoco import mjtObj
    from robosuite.utils.transform_utils import quat2axisangle
    from wrappers.models import CurrentObservation

    image, wrist = [np.ascontiguousarray(obs[camera+"_image"][::-1,::-1]) for camera in starts.geometry.CAMERAS.values()]
    pose = np.r_[obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"].copy()),obs["robot0_gripper_qpos"]].astype(np.float32)
    masks, camera_state = [],[]
    for camera in starts.geometry.CAMERAS.values():
        segmented = env.sim.render(width=256,height=256,camera_name=camera,segmentation=True)[::-1,::-1]
        mask = (segmented[:,:,0]==int(mjtObj.mjOBJ_GEOM)) & np.isin(segmented[:,:,1],selected)
        masks.append(mask)
        camera_id = env.sim.model.camera_name2id(camera)
        camera_state.append(np.r_[env.sim.data.cam_xpos[camera_id],env.sim.data.cam_xmat[camera_id],env.sim.model.cam_fovy[camera_id]])
    return CurrentObservation(image,wrist,pose,current_instruction), np.stack(masks), np.stack(camera_state)


def restore_pregrasp(env, saved):
    from mujoco import mjtJoint

    env.set_state(saved)
    assert np.array_equal(env.sim.get_state().flatten(),saved)
    obs = env.regenerate_obs_from_state(saved)
    actual = env.sim.get_state().flatten()
    model = env.sim.model
    quaternion_slots = set()
    for kind,start in zip(model.jnt_type,model.jnt_qposadr,strict=True):
        if kind in (int(mjtJoint.mjJNT_FREE),int(mjtJoint.mjJNT_BALL)):
            begin = 1 + int(start) + (3 if kind==int(mjtJoint.mjJNT_FREE) else 0)
            quaternion_slots.update(range(begin,begin+4))
    changed = np.flatnonzero(actual!=saved).tolist()
    delta = float(np.max(np.abs(actual-saved)))
    assert set(changed) <= quaternion_slots and delta <= 1e-12, (changed,delta)
    return obs,actual,delta,changed


def render(job, suite, scratch):
    import torch
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging

    assert "SLURM_JOB_ID" in os.environ and "H100" in torch.cuda.get_device_name().upper()
    p, fixed, probe, receipt = inputs(job)
    scratch = Path(scratch)
    gpu = os.environ["SLURM_JOB_ID"]
    log = BASE / f"GPU_{gpu}" / suite
    log.mkdir()
    vendor = ROOT / ("phase1/vendor/LIBERO" if suite == "clean" else "alignment/vendor/LIBERO-plus")
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT/("phase1/configs/libero" if suite=="clean" else "alignment/configs/libero_plus"))
    sys.path.insert(0,str(vendor))
    prepare_simulator_logging(log)
    bind_egl_to_current_cuda(log/"binding")
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs import env_wrapper
    from v149_background_contact_replay.replay import Trace

    assert Path(env_wrapper.__file__).resolve().is_relative_to(vendor.resolve())
    old = starts.read(starts.replay.PLAN)["cases"]
    cases = {case:case for case in fixed["episodes"]} if suite == "clean" else fixed["matched_pairs"]
    with np.load(receipt["snapshot_file"],allow_pickle=False) as states:
        for case,parent in cases.items():
            rec,settings = fixed["episodes"][parent],probe["cases"][case]
            spec = old[case]["case"]["spec"]
            seed = settings["seed"]
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            asset = vendor / "libero/libero"
            task = spec.get("name",spec["base_task_name"])
            bddl = asset / "bddl_files/libero_10" / f"{task}.bddl"
            assert Path(bddl).is_file()
            env = OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=256,camera_widths=256)
            try:
                env.seed(seed)
                env.reset()
                initial = torch.load(asset/"init_files/libero_10"/f"{spec['base_task_name']}.pruned_init",map_location="cpu",weights_only=False)[rec["init_id"]]
                assert array_hash(np.asarray(initial,dtype=np.float64)) == settings["raw_hash"]
                env.set_init_state(initial)
                for _ in range(10):
                    obs,_,_,_ = env.step([0,0,0,0,0,0,-1])
                reference = starts.archived_observation(settings)
                seg_geoms = starts.geometry.segmentation_geoms(env,Trace(env))[rec["target"]]
                camera,_,_ = target_observation(env,obs,seg_geoms,reference.instruction)
                assert array_hash(env.sim.get_state().flatten()) == settings["actual"]["post_warmup_simulator_state_sha256"]
                assert np.array_equal(camera.image,reference.image) and np.array_equal(camera.wrist_image,reference.wrist_image)
                assert np.array_equal(camera.proprio,reference.proprio)
                batch, report = {}, {}
                for lead, frame in zip(snapshots.LEADS,rec["frames"],strict=True):
                    frame_data = states[f"{parent}_s{frame}"]
                    archived_pose = states[f"{parent}_p{frame}"]
                    stamps = receipt["rows"][parent]
                    assert array_hash(frame_data) == stamps["state_hashes"][str(frame)]
                    assert array_hash(archived_pose) == stamps["proprio_hashes"][str(frame)]
                    obs,actual,delta,changed = restore_pregrasp(env,frame_data)
                    current,masks,extrinsics = target_observation(env,obs,seg_geoms,reference.instruction)
                    np.testing.assert_allclose(current.proprio,archived_pose,atol=1e-7,rtol=0)
                    for name,value in (("image",current.image),("wrist",current.wrist_image),("pose",current.proprio),
                                       ("masks",masks),("cameras",extrinsics)):
                        batch[f"{lead}_{name}"] = value
                    report[lead] = dict(frame=frame, archive_state_hash=array_hash(frame_data), exact_physics_hash=array_hash(actual),
                                        archived_quaternion_roundoff=delta, changed_quaternion_slots=changed, proprio=array_hash(current.proprio),
                                        rgb=[array_hash(current.image),array_hash(current.wrist_image)],
                                        mask=array_hash(masks), cameras=array_hash(extrinsics), mask_pixels=masks.sum(axis=(1,2)).tolist())
                np.savez_compressed(scratch/f"{case}.npz",**batch)
                write(log/f"{case}.json",dict(case=case,baseline=parent,suite=suite,start_exact=True,frames=report,
                                             frozen_plan=p["identity_sha256"]))
                print("MATCHED_RENDER",case,[(k,v["frame"],v["mask_pixels"]) for k,v in report.items()],flush=True)
            finally:
                env.close()


def timed_maps(rt,teacher,project,data,lead,rec,frame,probe,instruction):
    from wrappers.models import CurrentObservation
    from v204_local_foreground_alignment.extract import grids

    get = lambda key: data[f"{lead}_{key}"]
    current = CurrentObservation(get("image"),get("wrist"),get("pose"),instruction)
    seed = 250000+10000*rec["task"]+100*rec["init_id"]+frame
    hidden, proof = rt.action_conditioning_pass(current,seed)
    assert not proof["GT_future_in_condition"] and proof["camera_order"] == ["external","wrist"]
    mem = rt.memories(hidden,current)[0]
    arrays = dict(native=grids(mem,project["native"]),dinov2=clean_fits.teacher_grid(teacher,current,project["dinov2"]))
    scored = starts.maps(current,rec["task"],{k:v.cpu().numpy().astype(np.float16) for k,v in arrays.items()},probe)
    state = np.r_[np.eye(10)[rec["task"]],current.proprio,frame/520][None]
    for view, arms in scored.items():
        new_prior = predict(state,tuple(np.asarray(x) for x in probe["fitted_probes"][view]["prior"]))[0]
        delta = new_prior-arms["prior"]
        for k in arms:
            arms[k] += delta
    return scored


def score_all(job):
    import torch
    from transformers import Dinov2WithRegistersModel
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen

    allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, fixed, probe, receipt = inputs(job)
    gpu = os.environ["SLURM_JOB_ID"]
    base = BASE/f"GPU_{gpu}"
    base.mkdir()
    with TemporaryDirectory(prefix=f"researcher_pregrasp_{gpu}_",dir="/tmp") as temporary:
        scratch = Path(temporary)
        for suite in ("clean","plus"):
            subprocess.run([sys.executable,"-B","-u","-m","v250_background_pregrasp_replay.render_and_score",
                            "render",job,suite,temporary],check=True)
        native = screen.restore(base/"runtime",screen.checked())
        point = probe["source_checkpoint"]
        assert load(point["receipt"],native,read(probe["checkpoint_plan"]))["step"] == 10000
        assert native.teacher is None and fingerprint(native.model)==point["fingerprint"]
        native.model.eval()
        teacher, state = Dinov2WithRegistersModel.from_pretrained(str(clean_fits.DINO),local_files_only=True,output_loading_info=True)
        assert all(not state.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
        teacher.eval().requires_grad_(False).cuda()
        project = {k:torch.randn(d,64,generator=torch.Generator().manual_seed(24601)).cuda()/8
                   for k,d in (("native",2048),("dinov2",768))}
        sources, reports, maps = {}, {}, {}
        with torch.no_grad():
            for name,parent in {**{k:k for k in fixed["episodes"]},**fixed["matched_pairs"]}.items():
                suite = "clean" if name==parent else "plus"
                ref = base/suite/f"{name}.json"
                proof = read(ref)
                assert proof["frozen_plan"] == p["identity_sha256"] and proof["start_exact"]
                sources[str(ref)] = sha(ref)
                reports[name]=proof
                with np.load(scratch/f"{name}.npz",allow_pickle=False) as data:
                    maps[name] = {str(lead):timed_maps(native,teacher,project,data,lead,fixed["episodes"][parent],frame,
                                                       probe,probe["cases"][name]["actual"]["instruction"])
                                  for lead,frame in zip(snapshots.LEADS,fixed["episodes"][parent]["frames"],strict=True)}
        result = {}
        for case,parent in fixed["matched_pairs"].items():
            with np.load(scratch/f"{parent}.npz",allow_pickle=False) as anchor:
                for lead in map(str,snapshots.LEADS):
                    a,b = [reports[k]["frames"][lead] for k in (parent,case)]
                    assert all(a[k]==b[k] for k in ("frame","archive_state_hash","exact_physics_hash","proprio","mask","cameras")), (case,lead,a,b)
                    assert a["rgb"] != b["rgb"], (case,lead)
                    masks = anchor[f"{lead}_masks"]
                    views = {}
                    for i,view in enumerate(measure.CAMERAS):
                        support = measure.compact(starts.coverage_grid(masks[i]).ravel())
                        s1,s2 = maps[parent][lead][view],maps[case][lead][view]
                        views[view] = {arm:starts.score(s1[arm],s2[arm],support) for arm in starts.ARMS}
                    result[f"{case}:{lead}"] = dict(case=case,paired_clean=parent,lead=int(lead),task=fixed["episodes"][parent]["task"],views=views)
        assert fingerprint(native.model)==point["fingerprint"]
    assert not scratch.exists()
    write(base/"completed.json",dict(utc=now(),job=gpu,plan=p["identity_sha256"],snapshot_sha256=receipt["snapshot_sha256"],
          same_pose_camera_and_true_mask=True,results=result,sources=sources,plus_images_or_features_retained=False,
          new_scored_rollouts=0,new_training_updates=0,shared_writes=0))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","render"))
    cli.add_argument("snapshot_job",nargs="?")
    cli.add_argument("suite",choices=("clean","plus"),nargs="?")
    cli.add_argument("temporary",nargs="?")
    args=cli.parse_args()
    if args.stage=="freeze":
        freeze()
    elif args.stage=="run":
        score_all(args.snapshot_job)
    else:
        render(args.snapshot_job,args.suite,args.temporary)
