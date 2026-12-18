"""Run the fixed two geometry evaluations without changing signed training sources."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import ROOT, SHARED, digest, sha
from v112_fresh_head_evaluation.budget import used_bytes
from v133_new_visual_motion import development as runner
from v154_wrist_metric_correspondence.storage import EVAL_BYTES,TRAIN_BYTES
from v216_contact_direct import production as contact
from v221_surface_consistency import development as surface
from v227_clean_metric_geometry.depth import read
from v229_wrist_depth_policy import development as original, prepare as depth
from v232_wrist_height_policy import prepare as height


BASE = Path(__file__).resolve().parent
BRANCHES = {"depth":depth, "height":height}
FOLDERS = SHARED/"assets/cosmos_visual_alignment"
LEGACY_CAPACITY = original.capacity
LOAD_TRACE = original.json_lines
SUBMIT = runner.submit


def branch_arm(mode):
    return BRANCHES[mode].ARM


def capacity(mode):
    p = LEGACY_CAPACITY()
    other = BRANCHES["height" if mode=="depth" else "depth"].BASE.name
    asset = FOLDERS/other
    reserve = sum(max(0,limit-used_bytes(asset/part)) for part,limit in (("training",TRAIN_BYTES),("evaluation",EVAL_BYTES)))
    p["other_native_branch_remaining_capacity"][other] = reserve
    p["projected_bytes"] += reserve
    p["admitted"] = p["admitted"] and p["projected_bytes"]<=p["limit"]
    return p


def tagged_submit(mode,args,submit=SUBMIT):
    assert Path(args[-2])==BASE/"DEVELOPMENT_GPU.sbatch" and args[-1] in set(map(str,range(7)))
    return submit([*args,mode])


def height_trace(path):
    return [dict(row,depth=row["height_loss_metres"]) for row in LOAD_TRACE(path)]


def verified(mode):
    receipt = read(BASE/f"{mode}_plan.json")
    assert receipt["identity_sha256"]==digest({k:v for k,v in receipt.items() if k!="identity_sha256"})
    assert all(sha(p)==h for p,h in receipt["source_sha256"].items())
    model = BRANCHES[mode]
    assert receipt["training_plan"]==model.checked()["identity_sha256"]
    return receipt


def execute(mode,shard,pair_only=False):
    verified(mode)
    model = BRANCHES[mode]
    out = model.BASE/"development"
    arm = branch_arm(mode)
    assets = FOLDERS/model.BASE.name
    trace = height_trace if mode=="height" else LOAD_TRACE
    plan = out/"plan.json"
    with (
        patch.multiple(original,BASE=BASE,OUT=out,PLAN=plan,ARM=arm,ASSETS=assets,
                       TRAIN=model.OUT,checked=model.checked,json_lines=trace),
        patch.multiple(surface,BASE=BASE,OUT=out,PLAN=plan,ARM=arm,TRAIN=model.OUT,
                       LAST=15000,ASSETS=assets,training_plan=model.checked,freeze=original.freeze,
                       summarize_candidate=original.summarize),
        patch.object(contact,"room",lambda:capacity(mode)),
        patch.object(runner,"submit",lambda args:tagged_submit(mode,args)),
    ):
        if pair_only:
            original.summarize(read(plan))
        else:
            surface.execute(shard)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=BRANCHES)
    cli.add_argument("--shard",type=int,choices=range(7))
    cli.add_argument("--pair",action="store_true")
    args = cli.parse_args()
    execute(args.mode,args.shard,args.pair)
