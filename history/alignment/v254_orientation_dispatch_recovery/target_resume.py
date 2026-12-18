"""Use the same nonrecursive capacity path for the running DINO target endpoint."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import digest,now,sha,write
from v110_key_selected_evaluation.dispatch_ood import observe
from v227_clean_metric_geometry.depth import read
from . import resume as common


BASE = common.BASE
PLAN = BASE/"target_plan.json"
ORIGINAL_CAPACITY = common.target.capacity


def freeze():
    assert not PLAN.exists()
    p=common.target.checked()
    assert observe("7221852")[0] == "PENDING"
    release=common.target.OUT/"submission.json"
    ids=read(release)
    assert ids["training_job"]=="7221851" and ids["direct_job"]=="7221852"
    sources=(Path(__file__),Path(common.__file__),common.target.PLAN,release,
             BASE/"TARGET_CPU.sbatch",BASE/"TARGET_GPU.sbatch")
    locked=dict(utc=now(),training_plan=p["identity_sha256"],new_updates=p["new_updates"],
                original_controller=ids["direct_job"],training_job=ids["training_job"],
                sources={str(path):sha(path) for path in sources})
    locked["identity_sha256"]=digest(locked)
    write(PLAN,locked)
    print(locked["identity_sha256"],flush=True)


def capacity():
    with patch.object(common.contact,"room",common.SCANNER),patch.object(common.grip,"capacity",common.ORIGINAL_GRIP_CAPACITY):
        state=ORIGINAL_CAPACITY()
    extra=max(0,common.EVAL_BYTES-common.used_bytes(common.dino.ASSETS))
    state["v253_remaining_bytes"]=extra
    state["projected_bytes"]+=extra
    state["admitted"] = state["admitted"] and state["projected_bytes"]<=state["limit"]
    return state


def submit(args):
    assert Path(args[-2]) == common.target.BASE/"DEVELOPMENT_GPU.sbatch"
    return common.SUBMIT([*args[:-2],str(BASE/"TARGET_GPU.sbatch"),args[-1]])


def run(shard):
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items()) and p["training_plan"]==common.target.checked()["identity_sha256"]
    with patch.object(common.target,"capacity",capacity),patch.object(common.dispatcher,"submit",submit):
        common.target.development(shard)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--shard",type=int,choices=range(7))
    args=p.parse_args()
    freeze() if args.freeze else run(args.shard)
