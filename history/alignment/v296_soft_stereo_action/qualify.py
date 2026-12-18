"""Measure whether the stereo distribution changes action conditioning beyond its peak."""

from argparse import ArgumentParser
from math import log
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import predict, visual_design
from v227_clean_metric_geometry.depth import read
from v293_cross_view_target_agreement import screen as stereo
from v294_stereo_action_reader import qualify as hard
from v295_soft_stereo_evidence import screen as soft

BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"


class SoftReader(hard.JointReader):
    def action_masks(self,current,frame,features):
        task = self.by_text[current.instruction.strip().lower()]
        state = np.r_[np.eye(10)[task["task_index"]],current.proprio,frame/520.]
        points, uv = stereo.hypotheses(state[10:16],task["rig"],task["plane"],self.heights,self.resolution)
        if not len(points):
            return {a:np.zeros(196) for a in hard.ARMS[1:]}, 0
        pose = [predict(state[None],prior)[0] for prior,_ in self.fits]
        image = [predict(visual_design(features[i]),fit).ravel() for i,(_,fit) in enumerate(self.fits)]
        projected = soft.maps(pose,image,uv,self.shift)
        names = ("wrist_only","soft_joint","soft_shifted_partner")
        masks = {}
        for arm,name in zip(hard.ARMS[1:],names,strict=True):
            result = projected[name]
            delta = result-result.min()
            span = float(delta.max())
            if span <= 1e-8:
                return {a:np.zeros(196) for a in hard.ARMS[1:]}, 0
            masks[arm] = log(hard.ODDS_LIMIT)*delta/span
        return masks,len(points)


def freeze():
    assert not PLAN.exists()
    slurm_done((soft.BASE/"submission.txt").read_text().strip())
    q = hard.checked()
    evidence_path = soft.BASE/"verified.json"
    evidence = read(evidence_path)
    assert evidence["gate_passed"] and evidence["original_clean_only"]
    assert evidence["plan"] == read(soft.PLAN)["identity_sha256"]
    assert evidence["episodes"]==24 and len(evidence["rows"])==47
    assert evidence["policy_updates"]==evidence["new_rollouts"]==0
    references = (Path(__file__), BASE/"GPU.sbatch", BASE/"AUDIT_CPU.sbatch", hard.PLAN, soft.PLAN, evidence_path,
                  Path(soft.__file__),Path(hard.__file__), hard.BASE/"partner_shift_action_readback.json")
    plan = dict(q,utc=now(),source_sha256={**q["source_sha256"],**{str(f):sha(f) for f in references}},
                original_train_fits_unchanged=True,transform="min-max calibrated full map; log(2) within-wrist odds bound",
                soft_arms=dict(independent="wrist_only",joint_visual="soft_joint",shifted_partner="soft_shifted_partner"))
    plan["identity_sha256"] = digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    write(PLAN,plan)


def run():
    with patch.multiple(hard, BASE=BASE,PLAN=PLAN,JointReader=SoftReader):
        hard.run()


def audit(job):
    with patch.multiple(hard, BASE=BASE,PLAN=PLAN):
        hard.audit(job)
    main = read(BASE/"verified.json")
    assert sha(main["source"])==main["source_sha256"]
    raw = read(main["source"])
    old = read(hard.BASE/"partner_shift_action_readback.json")
    rows = []
    for now_row,prior in zip(raw["rows"],old["rows"],strict=True):
        assert now_row["key"]==prior["key"]
        scores = now_row["scores"]
        equal = scores["joint_visual"]["action_sha256"]==scores["shifted_partner"]["action_sha256"]
        rows.append(dict(key=prior["key"],hard_same=prior["exactly_equal"],soft_same=equal,stage=prior["stage"]))
    report = dict(plan=main["plan"],source_sha256=main["source_sha256"],original_clean_only=True,
                  changed_partner_actions_hard=sum(not r["hard_same"] for r in rows),
                  changed_partner_actions_soft=sum(not r["soft_same"] for r in rows),
                  total=len(rows),rows=rows)
    write(BASE/"partner_contrast.json",report)
    print("STEREO_PARTNER_CONTRAST", {k:v for k,v in report.items() if k!="rows"},flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","audit"))
    cli.add_argument("job",nargs="?")
    cmd=cli.parse_args()
    if cmd.stage=="audit":
        audit(cmd.job)
    else:
        {"freeze":freeze,"run":run}[cmd.stage]()
