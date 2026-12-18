"""Connect the clean-fitted joint target to the existing action reader."""

from argparse import ArgumentParser
from collections import defaultdict
from math import log
from pathlib import Path
import os
from time import perf_counter

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v33.evaluate import array_hash
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID, predict, ridge, visual_design, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as teacher_utils
from v248_wrist_target_residual.qualify import residual_fit
from v263_wrist_mass_preserving.attention import fixture, wrist_attention
from v293_cross_view_target_agreement import screen as stereo


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
REFERENCE = ROOT / "alignment/v216_contact_direct/production/GPU_7214347_matched_native/initial.json"
COMMON = ROOT / "alignment/v248_wrist_target_residual/production/plan.json"
ARMS = ("native", "independent", "joint_visual", "shifted_partner")
STD = 1 / 14
ODDS_LIMIT = 2.
MAE_LIMIT = 1.03


def bump(xy):
    return log(ODDS_LIMIT) * np.exp(-np.square(GRID-xy).sum(-1)/(2*STD**2))


class JointReader:
    def __init__(self, plan):
        self.fits = [[tuple(np.asarray(x) for x in fit) for fit in pair] for pair in plan["fits"]]
        self.heights = np.asarray(plan["heights"])
        self.resolution = plan["resolution"]
        self.shift = plan["pixel_shift"]
        self.by_text = {q["instruction"].strip().lower(): q for q in plan["tasks"]}

    def positions(self, state, features, task):
        pose, visual = [], []
        for k,(p,f) in enumerate(self.fits):
            pose.append(predict(state[None],p)[0])
            visual.append(predict(visual_design(features[k]),f).ravel())
        points, uv = stereo.hypotheses(state[10:16],task["rig"],task["plane"],self.heights,self.resolution)
        return stereo.locations(pose,visual,uv,self.shift), len(points)

    def action_masks(self, current, frame, features):
        task = self.by_text[current.instruction.strip().lower()]
        state = np.r_[np.eye(10)[task["task_index"]],current.proprio,frame/520.]
        angles, count = self.positions(state,features,task)
        candidates = {a:bump(angles[a][1]) for a in ARMS[1:]} if count else {a:np.zeros(196) for a in ARMS[1:]}
        return candidates, count


def freeze():
    assert not PLAN.exists()
    slurm_done("7229139")
    fixture_result = fixture()
    frozen, qualified = read(stereo.PLAN), read(stereo.RESULT)
    assert qualified["plan"] == frozen["identity_sha256"] and qualified["metrics"]["dinov2"]["passes"]
    assert qualified["only_original_clean"] and qualified["policy_updates"] == qualified["new_rollouts"] == 0
    assert all(sha(f) == h for f,h in frozen["sources"].items())
    data = read(stereo.measure.PLAN)
    calibration, planes = map(read,(stereo.camera.CALIBRATION,stereo.PLANES))
    resolver = {}
    for row in read(stereo.camera.DATASET)["episodes"]:
        idx, text = row["task_index"], row["instruction"]
        task = dict(task_index=idx,instruction=text,rig=calibration["camera_calibration"][text]["geometry"],
                    plane=planes["training_plane_medians"][str(idx)]["world_z"])
        assert resolver.setdefault(idx, task) == task
    assert set(resolver)==set(range(10))
    fits = []
    with np.load(stereo.ARCHIVE / "train.npz",allow_pickle=False) as archive:
        states, features = archive["states"],archive["dinov2"]
    for k,view in enumerate(stereo.VIEWS):
        idx = [i for i,r in enumerate(data["rows"]["train"]) if view in r["views"]]
        eps = np.array([data["rows"]["train"][i]["window"]["episode_index"] for i in idx])
        point = np.array([data["rows"]["train"][i]["views"][view]["target"]["center"] for i in idx])
        target = np.exp(-np.square(point[:,None]-GRID).sum(-1)/(2*(.65/14)**2))
        fits.append((ridge(states[idx],target,weight_by_episode(eps),.1),
                     residual_fit(states[idx],target,features[idx,k].astype(np.float32),eps)))
    cfg = read(COMMON)
    assert cfg["checkpoint"] == data["checkpoint"]
    assert len(cfg["validation_indices"]) == len(read(REFERENCE)["action_windows"]) == 142
    files = (Path(__file__), BASE/"GPU.sbatch",BASE/"AUDIT_CPU.sbatch",stereo.PLAN,stereo.RESULT,
             Path(stereo.__file__),COMMON,REFERENCE,teacher_utils.DINO/"config.json",teacher_utils.DINO/"model.safetensors")
    p = dict(utc=now(),conditions=list(ARMS),original_clean_only=True,
             checkpoint=data["checkpoint"],checkpoint_plan=data["checkpoint_plan"],
             validation_indices=cfg["validation_indices"],teacher="frozen DINOv2",fixture=fixture_result,
             fits=[[tuple(x.tolist() for x in pair) for pair in f] for f in fits],
             tasks=list(resolver.values()), heights=frozen["heights_above_training_table_m"],
             resolution=frozen["external_grid"],pixel_shift=frozen["shifted_partner"],fixed_sigma_in_grid_cells=1.,
             maximum_wrist_odds=ODDS_LIMIT,qualification_max_mae_ratio=MAE_LIMIT,
             source_sha256={str(f):sha(f) for f in files})
    reader = JointReader(p)
    with np.load(stereo.ARCHIVE / "validation.npz",allow_pickle=False) as archive:
        for state,x,row in zip(archive["states"],archive["dinov2"],qualified["rows"]["dinov2"],strict=True):
            actual,count = reader.positions(state,x.astype(np.float32),resolver[row["task"]])
            assert count==row["shared_hypotheses"]
            for name,xy in actual.items():
                np.testing.assert_allclose(xy,row["xy"][name],atol=1e-12,rtol=0)
    p["identity_sha256"] = digest(p)
    write(PLAN,p)


def checked():
    cfg = read(PLAN)
    assert cfg["identity_sha256"] == digest({k:v for k,v in cfg.items() if k!="identity_sha256"})
    assert cfg["original_clean_only"] and all(sha(f)==h for f,h in cfg["source_sha256"].items())
    return cfg


def run():
    import torch
    from transformers import Dinov2WithRegistersModel
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v218_proprio_memory_projection.screen import losses

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    cfg = checked()
    reader = JointReader(cfg)
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"GPU_{job}"
    out.mkdir()
    rt = screen.restore(out/"runtime",screen.checked())
    point = cfg["checkpoint"]
    assert load(point["receipt"],rt,read(cfg["checkpoint_plan"]))["step"] == 10000
    assert fingerprint(rt.model)==point["fingerprint"] and rt.teacher is None
    rt.model.eval()
    teacher, info = Dinov2WithRegistersModel.from_pretrained(str(teacher_utils.DINO),local_files_only=True,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    teacher.eval().requires_grad_(False).cuda()
    proj = torch.randn(768,64,generator=torch.Generator().manual_seed(24601)).cuda()/8
    data = Windows("validation")
    rows = []
    with torch.no_grad():
        for idx,old in zip(cfg["validation_indices"],read(REFERENCE)["action_windows"],strict=True):
            item = data.get(idx)
            assert item["split"]=="validation" and item["key"]==old["key"]
            current, seed = item["current"],168000+idx
            base = rt.predict_action(current,seed)
            assert losses(rt,base,item)==[old["mae"],old["first_four"]]
            if not rows:
                with wrist_attention(rt,torch.zeros(196,device="cuda")) as hooks:
                    assert np.array_equal(rt.predict_action(current,seed),base) and not hooks
            torch.cuda.synchronize()
            tick = perf_counter()
            features = teacher_utils.teacher_grid(teacher,current,proj).cpu().numpy().astype(np.float16).astype(np.float32)
            masks,count = reader.action_masks(current,data.spec(idx)["frame"],features)
            elapsed = perf_counter()-tick
            actions = {"native":base}
            for label,offset in masks.items():
                tensor = torch.as_tensor(offset,device="cuda",dtype=torch.float32)
                with wrist_attention(rt,tensor) as hooks:
                    actions[label] = rt.predict_action(current,seed)
                assert len(hooks)==(32 if count else 0)
                assert np.isfinite(actions[label]).all()
            if not rows:
                assert np.array_equal(rt.predict_action(current,seed),base)
            scores = {}
            for name,action in actions.items():
                mae,first = losses(rt,action,item)
                scores[name] = dict(mae=mae,first_four=first,action_sha256=array_hash(action),
                                    physical_max_delta=float(np.abs(action-base).max()))
            rows.append(dict(key=item["key"],episode=item["episode_index"],shared_hypotheses=count,
                             teacher_and_geometry_seconds=elapsed,scores=scores))
            if len(rows)%20==0:
                print("STEREO_CLEAN_ACTION_WINDOWS",len(rows),flush=True)
    assert fingerprint(rt.model)==point["fingerprint"] and len(rows)==142
    write(out/"completed.json",dict(utc=now(),plan=cfg["identity_sha256"],job=job,node=node["NodeList"],
          unchanged_native_weights=True,policy_updates=0,new_scored_rollouts=0,original_clean_only=True,rows=rows))


def audit(job):
    slurm_done(job)
    p = checked()
    raw = BASE / f"GPU_{job}/completed.json"
    r = read(raw)
    assert r["plan"]==p["identity_sha256"] and r["unchanged_native_weights"] and r["original_clean_only"]
    groups = defaultdict(list)
    for old,item in zip(read(REFERENCE)["action_windows"],r["rows"],strict=True):
        assert item["key"]==old["key"] and all(item["scores"]["native"][k]==old[k] for k in ("mae","first_four"))
        groups[item["episode"]].append(item)
    assert len(groups)==71 and r["policy_updates"]==r["new_scored_rollouts"]==0
    rng = np.random.default_rng(294).integers(len(groups),size=(10000,len(groups)))
    metrics = {}
    for key in ("mae","first_four"):
        score = {m:np.array([np.mean([x["scores"][m][key] for x in g]) for g in groups.values()]) for m in ARMS}
        metrics[key] = {m:dict(mean=float(v.mean()),ratio=float(v.mean()/score["native"].mean()),
                              paired_delta_95=np.quantile((v-score["native"])[rng].mean(1),[.025,.975]).tolist())
                        for m,v in score.items()}
    changed = {m:sum(x["scores"][m]["physical_max_delta"]>=.001 for x in r["rows"]) for m in ARMS}
    used = sum(x["shared_hypotheses"]>0 for x in r["rows"])
    candidate = "joint_visual"
    passed = all(m[candidate]["ratio"] <= p["qualification_max_mae_ratio"] for m in metrics.values())
    write(BASE/"verified.json",dict(utc=now(),plan=p["identity_sha256"],source=str(raw),source_sha256=sha(raw),
          held_episodes=len(groups),windows=len(r["rows"]),windows_with_a_projected_candidate=used,
          changed_actions_at_1e_3=changed,metrics=metrics,passes_clean_action_screen=passed and changed[candidate]>0,
          median_teacher_plus_geometry_ms=1000*float(np.median([x["teacher_and_geometry_seconds"] for x in r["rows"]])),
          policy_updates=0,new_scored_rollouts=0))
    print(metrics, "changed",changed,"clean tolerance passed",passed,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run","audit"))
    parser.add_argument("job",nargs="?")
    args = parser.parse_args()
    if args.stage == "audit":
        audit(args.job)
    else:
        {"freeze":freeze,"run":run}[args.stage]()
