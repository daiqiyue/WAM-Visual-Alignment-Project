"""Score archived command replay with a separately registered target in each scene."""

from argparse import ArgumentParser
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v33.evaluate import array_hash
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import measure, recover_and_compare as clean_fits
from v249_background_target_localization import diagnose as starts
from v249_background_target_localization.audit import scope
from . import render_and_score as replay


BASE = replay.BASE
PLAN = BASE / "registered_plan.json"


def freeze():
    assert not PLAN.exists()
    original = read(replay.PLAN)
    old = dict(line.split("=") for line in (BASE/"command_replay_submission.txt").read_text().splitlines())
    files = (Path(__file__),replay.PLAN,BASE/"REGISTERED_GPU.sbatch",BASE/"REGISTERED_CPU.sbatch", BASE/"command_replay_submission.txt")
    p = dict(utc=now(), renderer_plan=original["identity_sha256"], original_clean_fit=True, inherited_case_list=True,
             warm_render_job=old["gpu"], snapshot_job=old["snap"], compare="all planned pairs scored against scene-specific masks",
             primary="wrist, exact camera pose and silhouette", secondary="both views with per-scene labels and measured drift",
             no_plus_fit=True, sources={str(f):sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print(p["identity_sha256"],flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert p["no_plus_fit"] and all(sha(path)==h for path,h in p["sources"].items())
    return p


def reuse_local(tmp, old, suites):
    """Copy still-running render outputs between allocations on the same node only."""
    candidates = list(Path("/tmp").glob(f"researcher_pregrasp_{old}_*"))
    if len(candidates) != 1:
        return None
    root = candidates[0]
    previous = BASE/f"GPU_{old}"
    pending = {key:previous/suite/f"{key}.json" for key,suite in suites.items()}
    receipts = {}
    until = monotonic()+480
    while pending and root.is_dir() and monotonic()<until:
        for key,path in list(pending.items()):
            rendered = root/f"{key}.npz"
            if path.is_file() and rendered.is_file():
                try:
                    shutil.copyfile(rendered,tmp/f"{key}.npz")
                except FileNotFoundError:
                    return None
                receipts[key] = path
                del pending[key]
        if pending:
            sleep(4)
    return receipts if not pending else None


def pairs(a,b,truth_a,truth_b):
    # Localization per scene uses the true support projected by that scene.
    if truth_a is None or truth_b is None:
        return starts.score(a,b,None)
    rec = starts.score(a,b,truth_a)
    shadow = starts.score(b,b,truth_b)
    rec.update({k:shadow[k] for k in ("background_error_px","background_hit","background_margin")})
    return rec


def check_arrays(data,lead,stamp):
    def h(key):
        return array_hash(data[f"{lead}_{key}"])
    assert [h("image"),h("wrist")] == stamp["rgb"]
    assert (h("pose"),h("masks"),h("cameras")) == (stamp["proprio"],stamp["mask"],stamp["cameras"])


def geometry(clean,background,prev,nxt,lead,i):
    masks = clean[f"{lead}_masks"][i],background[f"{lead}_masks"][i]
    cams = clean[f"{lead}_cameras"][i],background[f"{lead}_cameras"][i]
    union = int((masks[0]|masks[1]).sum())
    iou = float((masks[0]&masks[1]).sum()/union) if union else None
    pixels = [int(m.sum()) for m in masks]
    assert [prev["mask_pixels"][i],nxt["mask_pixels"][i]] == pixels
    delta = np.abs(cams[0]-cams[1])
    result = dict(camera_exact=bool(np.array_equal(*cams)),mask_exact=bool(np.array_equal(*masks)),mask_iou=iou,
                  mask_pixels=pixels,camera_position_linf_m=float(delta[:3].max()),
                  camera_rotation_linf=float(delta[3:12].max()),camera_fovy_delta_deg=float(delta[12]))
    return result,[measure.compact(starts.coverage_grid(m).ravel()) for m in masks]


def score(tmp,receipt_paths,p,fixed,probe,archive,current_job,origin):
    import torch
    from transformers import Dinov2WithRegistersModel
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen

    out = BASE/f"REGISTERED_{current_job}"
    out.mkdir()
    native = screen.restore(out/"runtime",screen.checked())
    point = probe["source_checkpoint"]
    assert load(point["receipt"],native,read(probe["checkpoint_plan"]))["step"] == 10000
    assert native.teacher is None and fingerprint(native.model)==point["fingerprint"]
    native.model.eval()
    teacher, info = Dinov2WithRegistersModel.from_pretrained(str(clean_fits.DINO),local_files_only=True,output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    teacher.eval().requires_grad_(False).cuda()
    project = {k:torch.randn(d,64,generator=torch.Generator().manual_seed(24601)).cuda()/8 for k,d in (("native",2048),("dinov2",768))}
    reports = {case:read(path) for case,path in receipt_paths.items()}
    maps, rows = {},{}
    with torch.no_grad():
        for case,report in reports.items():
            assert report["frozen_plan"] == p["renderer_plan"] and report["start_exact"] and case==report["case"]
            clean = report["baseline"]
            assert clean == fixed["matched_pairs"].get(case,case)
            rec = fixed["episodes"][clean]
            with np.load(tmp/f"{case}.npz",allow_pickle=False) as data:
                maps[case]={}
                for lead,frame in zip(p["leads"],rec["frames"],strict=True):
                    stamp = report["frames"][str(lead)]
                    check_arrays(data,lead,stamp)
                    assert stamp["frame"] == frame and stamp["archive_state_hash"] == archive["rows"][clean]["state_hashes"][str(frame)]
                    assert stamp["proprio"] == archive["rows"][clean]["proprio_hashes"][str(frame)]
                    maps[case][lead] = replay.timed_maps(native,teacher,project,data,lead,rec,frame,probe,probe["cases"][case]["actual"]["instruction"])
    for case,clean in fixed["matched_pairs"].items():
        with (np.load(tmp/f"{clean}.npz",allow_pickle=False) as a, np.load(tmp/f"{case}.npz",allow_pickle=False) as b):
            for lead in p["leads"]:
                u,v = (reports[k]["frames"][str(lead)] for k in (clean,case))
                assert all(u[k] == v[k] for k in ("frame","archive_state_hash","exact_physics_hash","proprio")) and u["rgb"] != v["rgb"]
                assert reports[clean]["command_source_sha256"] == reports[case]["command_source_sha256"] == fixed["sources"][fixed["episodes"][clean]["actions"]]
                views, drift = {},{}
                for i,view in enumerate(measure.CAMERAS):
                    drift[view], truths = geometry(a,b,u,v,lead,i)
                    x,y = maps[clean][lead][view],maps[case][lead][view]
                    views[view] = {arm:pairs(x[arm],y[arm],*truths) for arm in starts.ARMS}
                rows[f"{case}:{lead}"] = dict(paired_clean=clean,case=case,task=fixed["episodes"][clean]["task"],lead=lead,
                                                 geometry=drift,views=views)
    assert fingerprint(native.model)==point["fingerprint"]
    return out,dict(plan=p["identity_sha256"],actual_renderer=origin, source_sha256={str(f):sha(f) for f in receipt_paths.values()},
                    new_training=0,new_policy_rollouts=0,plus_assets_retained=False,rows=rows,utc=now())


def run():
    import torch

    allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    sequence, fixed, probe, archive = replay.inputs(p["snapshot_job"])
    assert p["renderer_plan"] == sequence["identity_sha256"]
    p["leads"] = sequence["two_fixed_contact_leads"]
    own = os.environ["SLURM_JOB_ID"]
    suites = {**{case:"clean" for case in fixed["episodes"]},**{case:"plus" for case in fixed["matched_pairs"]}}
    with TemporaryDirectory(prefix=f"researcher_registered_{own}_",dir="/tmp") as tmp:
        scratch = Path(tmp)
        origin = p["warm_render_job"]
        receipts = reuse_local(scratch,origin,suites)
        if receipts is None:
            origin = own
            root = BASE/f"GPU_{origin}"
            root.mkdir()
            for suite in ("clean","plus"):
                subprocess.run([sys.executable,"-B","-u","-m","v250_background_pregrasp_replay.render_and_score",
                                "render",p["snapshot_job"],suite,tmp],check=True)
            receipts={case:root/suite/f"{case}.json" for case,suite in suites.items()}
        print("REGISTERED_RENDER_SOURCE",origin,len(receipts),flush=True)
        out,result = score(scratch,receipts,p,fixed,probe,archive,own,origin)
    assert not scratch.exists()
    write(out/"completed.json",result)


def audit(gpu):
    slurm_done(gpu)
    p = checked()
    protocol,fixed,_,_ = replay.inputs(p["snapshot_job"])
    source = BASE/f"REGISTERED_{gpu}"/"completed.json"
    x = read(source)
    assert x["plan"] == p["identity_sha256"] and x["new_training"] == x["new_policy_rollouts"] == 0 and not x["plus_assets_retained"]
    assert len(x["source_sha256"]) == 60 and all(sha(f)==h for f,h in x["source_sha256"].items())
    rows = x["rows"]
    leads = protocol["two_fixed_contact_leads"]
    assert set(rows)=={f"{case}:{lead}" for case in fixed["matched_pairs"] for lead in leads}
    scores = {}
    for view in measure.CAMERAS:
        scopes={}
        for lead in leads:
            source_rows = [r for r in rows.values() if r["lead"]==lead]
            drifts = [r["geometry"][view] for r in source_rows]
            exact = [r for r,d in zip(source_rows,drifts,strict=True) if d["camera_exact"] and d["mask_exact"]]
            overlaps = [d["mask_iou"] for d in drifts if d["mask_iou"] is not None]
            scopes[lead] = dict(all=scope(source_rows,view),exact_geometry=scope(exact,view),
                                exact_pairs=len(exact),min_mask_iou=min(overlaps) if overlaps else None,
                                max_camera_delta_m=max(d["camera_position_linf_m"] for d in drifts))
        scores[view]=scopes
    result = BASE / "verified_registered.json"
    assert not result.exists()
    write(result,dict(utc=now(),status="completed",plan=p["identity_sha256"],source_sha256=sha(source),scores=scores,
                      actual_renderer=x["actual_renderer"],total_pairs=len(rows),original_clean_only=True,plus_training_assets=0))
    print(scores,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","audit"))
    cli.add_argument("gpu",nargs="?")
    args=cli.parse_args()
    if args.stage=="freeze":
        freeze()
    elif args.stage=="run":
        run()
    else:
        audit(args.gpu)
