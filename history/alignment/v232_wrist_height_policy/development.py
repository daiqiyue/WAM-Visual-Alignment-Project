"""Directly evaluate the fixed clean height endpoint with the archived native comparator."""

from argparse import ArgumentParser
from unittest.mock import patch

from v33.common import SHARED
from v112_fresh_head_evaluation.budget import used_bytes
from v154_wrist_metric_correspondence.storage import EVAL_BYTES,TRAIN_BYTES
from v229_wrist_depth_policy import development as native

from .prepare import ARM,BASE,OUT as TRAIN,checked


OUT = BASE/"development"
ASSETS = SHARED/"assets/cosmos_visual_alignment"/BASE.name
PREVIOUS_CAPACITY = native.capacity
LOAD_TRACE = native.json_lines


def capacity():
    state = PREVIOUS_CAPACITY()
    path = ASSETS.parent/"v229_wrist_depth_policy"
    extra = sum(max(0,budget-used_bytes(path/part))
                for part,budget in (("training",TRAIN_BYTES),("evaluation",EVAL_BYTES)))
    state["other_native_branch_remaining_capacity"][path.name] = extra
    state["projected_bytes"] += extra
    state["admitted"] = state["admitted"] and state["projected_bytes"]<=state["limit"]
    return state


def trace_with_supervision(path):
    # The stable evaluator checks the cadence via its existing supervision field.
    return [dict(r,depth=r["height_loss_metres"]) for r in LOAD_TRACE(path)]


def run(shard,pair):
    with patch.multiple(native,BASE=BASE,OUT=OUT,PLAN=OUT/"plan.json",ARM=ARM,TRAIN=TRAIN,
                        ASSETS=ASSETS,capacity=capacity,checked=checked,json_lines=trace_with_supervision):
        native.run(shard,pair_only=pair)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--shard",type=int,choices=range(7))
    cli.add_argument("--pair",action="store_true")
    args = cli.parse_args()
    run(args.shard,args.pair)
