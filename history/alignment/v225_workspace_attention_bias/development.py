"""Directly score fixed wrist attention attenuation using the same v184 reference."""

from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

from v33.common import SHARED
from v110_key_selected_evaluation import policy as locked
from v112_fresh_head_evaluation.budget import used_bytes
from v154_wrist_metric_correspondence.storage import EVAL_BYTES
from v216_contact_direct import production as contact
from v224_pose_surface_prior import development as prior_eval
from v224_pose_surface_prior.policy import prior_from_receipt

from .bias import workspace_attention


BASE=Path(__file__).resolve().parent
OUT=BASE/"development"
ASSETS=SHARED/"assets/cosmos_visual_alignment/v225_workspace_attention_bias/evaluation"
ARM="workspace_wrist_attention_bias"
PRIOR_ASSETS=prior_eval.ASSETS
COMMON_CAPACITY=contact.room


class Policy(locked.Policy):
    def __init__(self,runtime,arm):
        super().__init__(runtime,arm)
        self.prior,_=prior_from_receipt()

    def action(self,current,seed):
        device=next(self.runtime.model.action_model.parameters()).device
        mask=self.prior.current_mask(current,device)
        index=self.calls
        if mask is None:
            result=super().action(current,seed)
            count,edited=0,[]
        else:
            with workspace_attention(self.runtime,mask) as edited:
                result=super().action(current,seed)
            count=int(mask.sum())
        if self.dest is not None and not getattr(self,"ipc_preflight_active",False):
            with (self.dest/"workspace_prior_trace.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(chunk=index,cells=count,biased_key_reads_per_denoising_step=edited))+"\n")
        return result


def capacity():
    result=COMMON_CAPACITY()
    reserve=max(0,EVAL_BYTES-used_bytes(PRIOR_ASSETS))
    result["v224_remaining_bytes"]=reserve
    result["projected_bytes"]+=reserve
    result["admitted"]=result["admitted"] and result["projected_bytes"]<=result["limit"]
    return result


def run():
    args=ArgumentParser(description=__doc__)
    args.add_argument("--shard",type=int,choices=range(7))
    shard=args.parse_args().shard
    with patch.multiple(prior_eval,BASE=BASE,OUT=OUT,PLAN=OUT/"plan.json",ASSETS=ASSETS,ARM=ARM,Policy=Policy),patch.object(contact,"room",capacity):
        prior_eval.execute(shard)


if __name__=="__main__": run()
