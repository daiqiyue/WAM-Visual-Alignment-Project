"""Audit two clean-fitted target probes on same-state native and background RGB."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v33.evaluate import array_hash
from v164_clean_object_registration import probe as geometry
from v182_joint_object_localization.probe import GRID, predict, ridge, visual_design, weight_by_episode
from v201_clean_foreground_support.masks import coverage_grid
from v227_clean_metric_geometry.depth import read
from v243_target_approach import replay
from v246_pregrasp_target_localization import measure, recover_and_compare as clean
from v248_wrist_target_residual.qualify import TEACHER_JOB, residual_fit


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARMS = ("prior", "prior_native", "prior_dino", "prior_shifted_dino")


def freeze_probes(original, trained):
    fitted = {}
    with np.load(trained, allow_pickle=False) as data:
        for view_index, view in enumerate(measure.CAMERAS):
            ids = [i for i, r in enumerate(original["rows"]["train"]) if view in r["views"]]
            rows = [original["rows"]["train"][i] for i in ids]
            episode = np.array([r["window"]["episode_index"] for r in rows])
            state = data["states"][ids]
            center = np.array([r["views"][view]["target"]["center"] for r in rows])
            truth = np.exp(-np.square(center[:, None] - GRID).sum(-1) / (2 * (.65 / 14)**2))
            fitted[view] = dict(episodes=len(set(episode)), windows=len(rows),
                                prior=ridge(state, truth, weight_by_episode(episode), .1))
            for name in clean.SOURCES:
                feature = data[name][ids, view_index].astype(np.float32)
                fitted[view][name] = residual_fit(state,truth,feature,episode)
    return {view:{k:[a.tolist() for a in v] if isinstance(v,tuple) else v for k,v in comp.items()}
            for view,comp in fitted.items()}


def freeze():
    assert not PLAN.exists()
    original, fitting_plan = clean.checked()
    source = clean.BASE / f"comparison_GPU_{TEACHER_JOB}"
    archive = source / "train.npz"
    proof = read(source / "completed.json")
    assert fitting_plan["identity_sha256"] == proof["plan"] and sha(archive) == proof["sources"][str(archive)]
    # Perform all fitting before opening any of the diagnostic RGB images.
    probes = freeze_probes(original,archive)
    old = read(replay.PLAN)
    assert old["identity_sha256"] == digest({k:v for k,v in old.items() if k != "identity_sha256"})
    before = [Path(__file__),BASE/"DIAGNOSE_GPU.sbatch",BASE/"AUDIT_CPU.sbatch",BASE/"audit.py",clean.PLAN,measure.PLAN,
              clean.BASE/"verified_comparison.json",replay.PLAN,archive,source/"completed.json"]
    files = {str(f):sha(f) for f in before}
    cases = {}
    for case, row in sorted(old["cases"].items()):
        folder = Path(row["metadata"]).parent
        image, guard = (folder/f for f in ("first_current_before_guard.npz","canonical_start_guard.json"))
        actual = read(guard)
        assert actual["passed"] and actual["canonical"] == row["case"]["canonical_start_reference"]
        opts = row["case"]["spec"]
        expected = read(actual["canonical"])
        assert all(actual["actual"][k] == expected[k] for k in actual["actual"])
        for f in (image,guard,Path(actual["canonical"]),Path(row["metadata"]),Path(row["initial"])):
            files[str(f)] = sha(f)
        assert files[row["metadata"]] == row["metadata_sha256"]
        cases[case] = dict(task=row["case"]["task_index"], init_id=opts["init_state_id"], suite=row["case"]["suite"],
                           target=row["target"], data=str(image), start_guard=str(guard), actual=actual["actual"],
                           init_file=row["init"], bddl=row["bddl"], initial_state=row["initial"], raw_hash=row["raw"],
                           seed=opts["policy_seed"], background_success=row["success"] if row["case"]["suite"]=="plus" else None)
        if row["case"]["suite"] == "clean":
            for name in ("init", "bddl"):
                files[row[name]] = old["sources"][row[name]]
    pairs = {}
    for name,r in cases.items():
        if r["suite"] == "plus":
            same = f"clean_t{r['task']:02d}_i{r['init_id']:02d}"
            key = ("instruction", "proprio_sha256", "post_warmup_simulator_state_sha256")
            assert all(r["actual"][k] == cases[same]["actual"][k] for k in key)
            assert r["target"] == cases[same]["target"] and r["raw_hash"] == cases[same]["raw_hash"]
            pairs[name] = same
    assert len(cases)==60 and len(pairs)==40 and len(set(pairs.values()))==20
    p = dict(utc=now(), only_clean_fit=True, labels_never_in_model_input=True, plus_diagnose_only=True,
             scoring="mean target-center distance, support hit rate, heatmap margin and drift, by task",
             scope="40 exposed background starts and 20 matched clean starts; before any policy action",
             visible_target="maximum native tile coverage >= .10, from clean canonical same-state segmentation",
             no_new_policy_rollouts=True, source_checkpoint=original["checkpoint"], checkpoint_plan=original["checkpoint_plan"],
             fitted_probes=probes, cases=cases,pairs=pairs, sources=files)
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print(p["identity_sha256"],len(cases),len(pairs),flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert p["only_clean_fit"] and p["plus_diagnose_only"] and p["labels_never_in_model_input"]
    assert all(sha(f) == h for f,h in p["sources"].items())
    return p


def archived_observation(case):
    from wrappers.models import CurrentObservation

    with np.load(case["data"], allow_pickle=False) as data:
        image, wrist, state = (data[k] for k in ("image","wrist_image","proprio"))
        instruction = str(data["instruction"].item())
    actual = case["actual"]
    for val,name in ((image,"image"),(wrist,"wrist"),(state,"proprio")):
        assert array_hash(val) == actual[f"{name}_sha256"]
    assert image.shape == wrist.shape == (256,256,3) and state.shape == (8,)
    assert instruction == actual["instruction"]
    return CurrentObservation(image,wrist,state,instruction)


def masking(clean_case, out):
    import torch
    from libero.libero.envs import OffScreenRenderEnv
    from mujoco import mjtObj
    from robosuite.utils.transform_utils import quat2axisangle
    from v149_background_contact_replay.replay import Trace

    seed = clean_case["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    env = OffScreenRenderEnv(bddl_file_name=clean_case["bddl"], camera_heights=256,camera_widths=256)
    try:
        raw = torch.load(clean_case["init_file"],map_location="cpu",weights_only=False)[clean_case["init_id"]]
        assert array_hash(np.asarray(raw,dtype=np.float64)) == clean_case["raw_hash"]
        env.seed(seed)
        env.reset()
        env.set_init_state(raw)
        for _ in range(10):
            obs,_,_,_ = env.step([0,0,0,0,0,0,-1])
        actual_state = env.sim.get_state().flatten()
        state = np.r_[obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"].copy()),obs["robot0_gripper_qpos"]].astype(np.float32)
        expected = clean_case["actual"]
        current = archived_observation(clean_case)
        rgb_errors = {}
        for view,camera in geometry.CAMERAS.items():
            rendered = np.ascontiguousarray(obs[camera+"_image"][::-1,::-1])
            archived = getattr(current,view)
            rgb_errors[view] = dict(exact=bool(np.array_equal(rendered,archived)),
                                    max_abs=int(np.abs(rendered.astype(np.int16)-archived).max()))
        write(out, dict(rgb=rgb_errors,state=array_hash(actual_state),proprio=array_hash(state),expected=expected))
        assert array_hash(actual_state) == expected["post_warmup_simulator_state_sha256"]
        assert array_hash(state) == expected["proprio_sha256"]
        assert all(v["exact"] for v in rgb_errors.values()), rgb_errors
        geoms = geometry.segmentation_geoms(env,Trace(env)).get(clean_case["target"])
        assert geoms is not None, clean_case["target"]
        results = {}
        for view,camera in geometry.CAMERAS.items():
            seg = env.sim.render(width=256,height=256,camera_name=camera,segmentation=True)[::-1,::-1]
            mask = (seg[:,:,0]==int(mjtObj.mjOBJ_GEOM)) & np.isin(seg[:,:,1],geoms)
            results[view] = dict(visible_pixels=int(mask.sum()), support=measure.compact(coverage_grid(mask).ravel()))
        return results
    finally:
        env.close()


def maps(current, task, arrays, p):
    state = np.r_[np.eye(10)[task],current.proprio,0.][None]
    scores = {}
    for idx,view in enumerate(measure.CAMERAS):
        fits = p["fitted_probes"][view]
        prior = predict(state, tuple(np.asarray(x) for x in fits["prior"]))[0]
        corrections = {}
        for name in clean.SOURCES:
            features = visual_design(arrays[name][idx].astype(np.float32))
            corrections[name] = predict(features, tuple(np.asarray(x) for x in fits[name])).ravel()
        rolled = np.roll(corrections["dinov2"].reshape(14,14),(5,7),axis=(0,1)).ravel()
        scores[view] = dict(zip(ARMS,(prior,prior+corrections["native"],prior+corrections["dinov2"],prior+rolled),strict=True))
    return scores


def score(a,b,support):
    assert np.isfinite([a,b]).all()
    ia,ib = a.argmax(),b.argmax()
    base = dict(argmax_drift_px=float(256*np.linalg.norm(GRID[ia]-GRID[ib])),
                score_rms=float(np.sqrt(np.mean((a-b)**2))))
    if support is None:
        return dict(**base,clean_error_px=None,background_error_px=None)
    target = np.array(support["center"])
    inside = np.array(support["support"],dtype=int)
    outside = np.setdiff1d(np.arange(196),inside)
    return dict(**base,clean_error_px=float(256*np.linalg.norm(GRID[ia]-target)),
                background_error_px=float(256*np.linalg.norm(GRID[ib]-target)),
                clean_hit=bool(ia in inside),background_hit=bool(ib in inside),
                clean_margin=float(a[inside].max()-a[outside].max()),background_margin=float(b[inside].max()-b[outside].max()))


def run():
    import torch
    from transformers import Dinov2WithRegistersModel
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v204_local_foreground_alignment.extract import grids

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"GPU_{job}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(replay.VENDOR))
    prepare_simulator_logging(out)
    bind_egl_to_current_cuda(out/"binding")
    mask_proof = {}
    for key in sorted(set(p["pairs"].values())):
        mask_proof[key] = masking(p["cases"][key],out/f"render_guard_{key}.json")
        print("MATCHED_TARGET_MASK",key,{k:v["visible_pixels"] for k,v in mask_proof[key].items()},flush=True)
    rt = screen.restore(out/"runtime",screen.checked())
    point = p["source_checkpoint"]
    assert load(point["receipt"],rt,read(p["checkpoint_plan"]))["step"] == 10000
    assert fingerprint(rt.model) == point["fingerprint"] and rt.teacher is None
    rt.model.eval()
    teacher, info = Dinov2WithRegistersModel.from_pretrained(str(clean.DINO),local_files_only=True,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    teacher.eval().requires_grad_(False).cuda()
    projection = {k:torch.randn(d,64,generator=torch.Generator().manual_seed(24601)).cuda()/8
                  for k,d in (("native",2048),("dinov2",768))}
    outputs = {}
    with torch.no_grad():
        for key,row in p["cases"].items():
            current = archived_observation(row)
            seed = 249000 + 100 * row["task"] + row["init_id"]
            h,meta = rt.action_conditioning_pass(current,seed)
            assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external","wrist"]
            mem = rt.memories(h,current)[0]
            arrays = dict(native=grids(mem,projection["native"]),dinov2=clean.teacher_grid(teacher,current,projection["dinov2"]))
            arrays = {key:value.cpu().numpy().astype(np.float16) for key,value in arrays.items()}
            outputs[key] = maps(current,row["task"],arrays,p)
    assert fingerprint(rt.model) == point["fingerprint"]
    rows = {}
    for key,match in p["pairs"].items():
        results = {}
        for view in measure.CAMERAS:
            truth = mask_proof[match][view]["support"]
            results[view] = {arm:score(outputs[match][view][arm],outputs[key][view][arm],truth) for arm in ARMS}
            assert np.array_equal(outputs[match][view]["prior"],outputs[key][view]["prior"])
        rows[key] = dict(task=p["cases"][key]["task"],paired_clean=match,views=results)
    paths = {name:sha(out/f"render_guard_{name}.json") for name in mask_proof}
    write(out/"completed.json",dict(utc=now(),job=job,node=node["NodeList"],plan=p["identity_sha256"],
          no_policy_rollouts=True,new_policy_updates=0,plus_features_saved=False,shared_writes=0,
          mask_proof=mask_proof,exact_render_guards=paths,pairs=rows))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run"))
    freeze() if cli.parse_args().stage == "freeze" else run()
