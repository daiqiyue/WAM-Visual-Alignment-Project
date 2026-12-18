"""Dispatch the sealed surface-orientation endpoint with a nonrecursive capacity scan."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v112_fresh_head_evaluation.budget import used_bytes
from v133_new_visual_motion import development as dispatcher
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct import production as contact
from v227_clean_metric_geometry.depth import read
from v237_grip_relative_surface import production as grip
from v242_grip_surface_orientation import production as orientation
from v248_wrist_target_residual import production as target
from v253_dino_wrist_action_bias import development as dino


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
SCANNER = contact.room
ORIGINAL_CAPACITY = orientation.capacity
ORIGINAL_GRIP_CAPACITY = grip.capacity
SUBMIT = dispatcher.submit


def freeze():
    assert not PLAN.exists()
    assert observe("7220865") == ("FAILED","1:0")
    slurm_done("7220864")
    evidence=orientation.OUT/"verified_15000.json"
    trained=orientation.checked()
    assert read(evidence)["verified_updates"]==5000 and read(evidence)["verified_auxiliary"]==1250
    assert not (orientation.BASE/"development/plan.json").exists()
    failed=orientation.BASE/"dispatch-7220865.log"
    assert "RecursionError" in failed.read_text() and "surface.publish" in failed.read_text()
    nested=BASE/"dispatch-7222930.log"
    prior_attempt=BASE/"failures/CPU_7222930/plan.json"
    assert observe("7222930") == ("FAILED","1:0") and "RecursionError" in nested.read_text()
    files=(Path(__file__),BASE/"RECOVERY_CPU.sbatch",BASE/"RECOVERY_GPU.sbatch",orientation.PLAN,evidence,failed,nested,prior_attempt)
    p=dict(utc=now(),model=trained["identity_sha256"],previous_cpu="7220865",zero_preexisting_rollouts=True,
           correction="keep both contact scanner and grip capacity unwrapped while calculating nested reserves",
           sources={str(f):sha(f) for f in files})
    p["identity_sha256"]=digest(p)
    write(PLAN,p)
    print(p["identity_sha256"],flush=True)


def capacity():
    with patch.object(contact,"room",SCANNER),patch.object(grip,"capacity",ORIGINAL_GRIP_CAPACITY):
        state=ORIGINAL_CAPACITY()
    reserves={"v248":max(0,TRAIN_BYTES-used_bytes(target.ASSETS/"training")) + max(0,EVAL_BYTES-used_bytes(target.ASSETS/"evaluation")),
              "v253":max(0,EVAL_BYTES-used_bytes(dino.ASSETS))}
    state["concurrent_wrist_reserves"]=reserves
    state["projected_bytes"] += sum(reserves.values())
    state["admitted"] = state["admitted"] and state["projected_bytes"] <= state["limit"]
    return state


def submit(args):
    assert Path(args[-2]) == orientation.BASE/"DEVELOPMENT_GPU.sbatch"
    return SUBMIT([*args[:-2],str(BASE/"RECOVERY_GPU.sbatch"),args[-1]])


def run(shard):
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items()) and p["model"]==orientation.checked()["identity_sha256"]
    with patch.object(orientation,"capacity",capacity),patch.object(dispatcher,"submit",submit):
        orientation.development(shard)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--freeze",action="store_true")
    cli.add_argument("--shard",type=int,choices=range(7))
    args=cli.parse_args()
    freeze() if args.freeze else run(args.shard)
