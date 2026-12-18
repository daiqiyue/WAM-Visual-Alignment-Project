"""Evaluate the signed all-reader endpoint under the original direct protocol."""

from argparse import ArgumentParser
from unittest.mock import patch

from v33.common import SHARED
from v112_fresh_head_evaluation.budget import used_bytes
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v216_contact_direct import production as contact
from v221_surface_consistency import development as surface

from .train import ARM, BASE, OUT as TRAIN, configure_training


OUT = BASE / "development"
ASSETS = SHARED / "assets/cosmos_visual_alignment/v223_all_reader_surface"
PRIOR_ASSETS = surface.ASSETS
COMMON_CAPACITY = contact.room


def capacity():
    result = COMMON_CAPACITY()
    reserve = {part:max(0,size-used_bytes(PRIOR_ASSETS/part))
               for part,size in (("training",TRAIN_BYTES),("evaluation",EVAL_BYTES))}
    result["v221_remaining_bytes"] = reserve
    result["projected_bytes"] += sum(reserve.values())
    result["admitted"] = result["admitted"] and result["projected_bytes"] <= result["limit"]
    return result


def run():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--shard",type=int,choices=range(7))
    cli.add_argument("--pair",action="store_true")
    args = cli.parse_args()
    with configure_training(), patch.multiple(surface, BASE=BASE, OUT=OUT, PLAN=OUT/"plan.json", ARM=ARM,
                                               TRAIN=TRAIN, ASSETS=ASSETS), patch.object(contact,"room",capacity):
        surface.pair() if args.pair else surface.execute(args.shard)


if __name__ == "__main__":
    run()
