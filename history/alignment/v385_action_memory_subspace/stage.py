"""Check whether clean-learned action directions retain paired background corrections."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v375_current_spatial_envelope.spatial import POSITIONS
from v376_spatial_band_causality.probe import packed, with_current
from v377_temporal_background_transfer import probe as transfer
from v384_patch_detail_alignment import stage as detail_stage

from . import operators, screen


BASE = screen.BASE
PLAN = BASE / "stage_plan.json"
DIAGNOSTIC = {"matched_action": "action_subspace", "matched_variance": "variance_subspace"}
BASELINES = ("background", "current_both", "pose_only")


def lock():
    prior,fit = transfer.checked(),read(BASE/"verified.json")
    assert fit["plan"]==screen.checked()["identity_sha256"]
    assert fit["optimizer_updates"]==fit["plus_inputs"]==0 and sha(fit["fit_receipt"])==fit["fit_sha256"]
    pairs = read(transfer.ARCHIVE)
    detail = read(detail_stage.BASE/"independent_stage_20261122.json")
    pose_control = detail_stage.BASE/"GPU_7240661/completed_stage.json"
    assert sha(pose_control)==detail["stage_sha256"]
    files = (Path(__file__),screen.PLAN,BASE/"GPU_STAGE.sbatch",BASE/"verified.json",Path(fit["fit_receipt"]),
             transfer.PLAN,transfer.ARCHIVE,pose_control,*map(Path,pairs["sources"]))
    plan = dict(utc=now(),checkpoint=prior["checkpoint"],pairs=prior["groups"],pose_control=str(pose_control),
                fit_receipt=fit["fit_receipt"],scope="fixed exposed backgrounds only after clean fitting",
                diagnostic_controls="same-state projected clean delta at matched physical memory L2 before BF16 writing",
                optimizer_updates=0,new_rollouts=0,sources={str(f):sha(f) for f in files})
    plan["identity_sha256"] = digest(plan)
    assert not PLAN.exists()
    write(PLAN,plan)
    return plan


def checked():
    p = read(PLAN)
    assert digest({k:v for k,v in p.items() if k!="identity_sha256"})==p["identity_sha256"]
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def render(suite,scratch):
    checked()
    with patch.object(transfer,"BASE",BASE):
        transfer.render(suite,scratch)


def score(rt,out,plan,scratch):
    from v273_wrist_region_action_causality import diagnose as native
    from wrappers.models import CurrentObservation

    reference = read(transfer.ARCHIVE)
    for source,receipt in reference["sources"].items():
        path = Path(source)
        assert sha(out/path.parent.name/path.name)==receipt
    anchor = {x["case"]:x for x in reference["rows"]}
    previous = {(x["case"],x["phase"]):x for x in read(plan["pose_control"])["rows"]}
    cases = transfer.prior.old.starts.checked()["cases"]
    axes,banks = screen.assets(read(plan["fit_receipt"]),"cuda")
    idx = POSITIONS.cuda().reshape(-1)
    rows = []
    for clean,variants in plan["pairs"].items():
        instruction = cases[clean]["actual"]["instruction"]
        clean_mems = {}
        for case in variants:
            assert instruction==cases[case]["actual"]["instruction"]
            row = anchor[case]
            with (np.load(Path(scratch)/f"{clean}.npz",allow_pickle=False) as left,
                  np.load(Path(scratch)/f"{case}.npz",allow_pickle=False) as right):
                for phase,compare in row["phases"].items():
                    for name,suite,data in ((clean,"clean",left),(case,"plus",right)):
                        receipt = read(out/suite/f"{name}.json")["frames"][phase]
                        assert receipt["exact_physics_hash"]==compare["physics"]
                        transfer.prior.geometry.check_arrays(data,phase,receipt)
                    a,b = (CurrentObservation(*(d[f"{phase}_{key}"] for key in ("image","wrist","pose")),instruction)
                           for d in (left,right))
                    seed,known = compare["seed"],compare["plans"]
                    if phase not in clean_mems:
                        clean_mems[phase] = native.memory(rt,a,seed)
                        np.testing.assert_array_equal(native.action(rt,a,seed,clean_mems[phase]),known["clean"])
                    raw = native.memory(rt,b,seed)
                    current,desired = packed(raw,idx),packed(clean_mems[phase],idx)
                    np.testing.assert_array_equal(native.action(rt,b,seed,raw),known["background"])
                    full = with_current(raw,desired,idx)
                    np.testing.assert_array_equal(native.action(rt,b,seed,full),known["current_both"])
                    fit_arms = {k:screen.policy_memory(raw,b,idx,axes[k],banks[k][instruction]) for k in screen.METHODS}
                    commands = {k:native.action(rt,b,seed,v).tolist() for k,(v,_) in fit_arms.items()}
                    delta = desired-current
                    amount = {k:operators.projected(delta,axes[k]) for k in screen.METHODS}
                    minimum = min(float(x.norm()) for x in amount.values())
                    assert minimum>0.
                    realised = {}
                    for label,k in DIAGNOSTIC.items():
                        corrected = operators.apply(raw,current,amount[k]*(minimum/amount[k].norm()),axes[k],idx)
                        realised[label] = float((packed(corrected,idx)-current).norm())
                        commands[label] = native.action(rt,b,seed,corrected).tolist()
                    old = previous[(case,phase)]
                    assert old["clean"]==clean and old["seed"]==seed and old["task"]==row["task"]
                    commands["pose_only"] = old["plans"]["pose_only"]
                    rows.append(dict(case=case,clean=clean,phase=phase,seed=seed,task=row["task"],commands=commands,
                                     edited={k:x[1]["changed"] for k,x in fit_arms.items()},
                                     joint_energy_fraction={k:float(v.square().sum()/delta.square().sum()) for k,v in amount.items()},
                                     equalized_BF16_l2=realised))
    assert len(rows)==48
    return rows


@torch.no_grad()
def run():
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    alloc = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
    plan = lock()
    out = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"; out.mkdir()
    with TemporaryDirectory(prefix="researcher_joint_action_span_",dir="/tmp") as scratch:
        for suite in ("clean","plus"):
            subprocess.run([sys.executable,"-B","-u","-m","v385_action_memory_subspace.stage","render",suite,scratch],check=True)
        spec = gallery.checked()
        rt = native.restored(out,plan,spec["source_checkpoint"],spec)
        stamp = FrozenCheckpointFingerprint(); before = stamp(rt.model)
        assert before==spec["source_checkpoint"]["fingerprint"]
        rt.model.eval().requires_grad_(False)
        rows = score(rt,out,plan,scratch)
        assert before==stamp(rt.model)
    write(out/"completed_stage.json",dict(utc=now(),plan=plan["identity_sha256"],rows=rows,node=alloc["NodeList"],
                                          frozen=True,optimizer_updates=0,new_rollouts=0))


def audit(job):
    slurm_done(job)
    p = checked(); source = BASE/f"GPU_{job}/completed_stage.json"; raw = read(source)
    assert raw["plan"]==p["identity_sha256"] and raw["frozen"] and raw["optimizer_updates"]==raw["new_rollouts"]==0
    refs = {r["case"]:r for r in read(transfer.ARCHIVE)["rows"]}
    results = {}
    for phase in ("first","second"):
        sample = [r for r in raw["rows"] if r["phase"]==phase]
        assert len(sample)==24 and {r["case"] for r in sample}==refs.keys()
        errors = []
        for r in sample:
            record = refs[r["case"]]["phases"][phase]
            assert record["seed"]==r["seed"]
            known = record["plans"]
            arms = {k:known[k] for k in BASELINES[:2]} | r["commands"]
            assert all(np.asarray(x).shape==(8,7) and np.isfinite(x).all() for x in arms.values())
            errors.append((r,{k:transfer.first_four_error(v,known["clean"]) for k,v in arms.items()}))
        ratios = [max(r["equalized_BF16_l2"].values())/max(min(r["equalized_BF16_l2"].values()),1e-8) for r in sample]
        results[phase] = dict(cases=len(errors),median_RMS={k:float(np.median([v[k] for _,v in errors])) for k in errors[0][1]},
                              action_vs_variance=transfer.paired(errors,"action_subspace","variance_subspace"),
                              action_vs_native=transfer.paired(errors,"action_subspace","background"),
                              action_vs_pose_only=transfer.paired(errors,"action_subspace","pose_only"),
                              matched_reference_action_vs_variance=transfer.paired(errors,"matched_action","matched_variance"),
                              median_BF16_dose_ratio=float(np.median(ratios)),maximum_BF16_dose_ratio=float(max(ratios)),
                              edited={k:sum(r["edited"][k] for r in sample) for k in screen.METHODS})
    write(BASE/"stage_verified.json",dict(utc=now(),job=job,plan=p["identity_sha256"],source_sha256=sha(source),
                                           scope="diagnostic fixed background states",results=results,optimizer_updates=0,new_rollouts=0))
    print(results,flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("run","render","audit")); cli.add_argument("args",nargs="*")
    a = cli.parse_args(); {"run":run,"render":render,"audit":audit}[a.mode](*a.args)
