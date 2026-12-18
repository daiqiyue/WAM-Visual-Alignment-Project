"""Test whether an empty-grasp readout can guide alternative native action samples."""

from argparse import ArgumentParser
from collections import defaultdict, deque
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit

from v33.common import ROOT as PROJECT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v124_future_noise_medoid.consensus import DRAW_OFFSETS
from v166_clean_object_motion_readout.probe import read
from v218_proprio_memory_projection import paired_anchored as anchor
from v218_proprio_memory_projection import paired_coc as base
from v218_proprio_memory_projection import paired_reset_retry as retry

from . import contact_observability as signal


ROOT=signal.BASE/"lift_policy"
PLAN=ROOT/"plan.json"
ARMS=("native","ungated_lift_resample","contact_lift_resample")


def lift_threshold(label_report):
    manifest=read(PROJECT/"dataset_split_v3.json")
    dataset=PROJECT/"phase1/assets"/manifest["repo_id"]/"data/chunk-000"
    by_episode=defaultdict(list)
    for f,h in label_report["source_sha256"].items():
        assert sha(f)==h
        for row in read(f)["rows"]:
            if row["split"]=="train" and row["held"] and row["frame"]>=16 and row["frame"]%8==0:
                by_episode[row["episode"]].append(row["frame"])
    upward=[]
    for ep,indices in by_episode.items():
        piece=pq.read_table(dataset/f"episode_{ep:06d}.parquet",columns=["action"])
        moves=np.asarray(piece["action"].to_pylist())
        for index in indices:
            chunk=moves[index:index+4]
            if len(chunk)==4 and (chunk[:,6]<.5).all() and chunk[:,2].mean()>0:
                upward.append(float(chunk[:,2].mean()))
    assert len(upward)>100
    return float(np.quantile(upward,.25)),len(by_episode),len(upward)


def freeze():
    prior,strict=anchor.checked()
    source=signal.BASE/"replan_readback.json"
    measured=signal.BASE/"background_transfer/verified.json"
    receipt=signal.BASE/"background_transfer/submission.json"
    transfer=read(measured)
    assert transfer["eligible"]==transfer["physical_replays"]==80 and not transfer["fitted_on_plus"]
    assert transfer["new_scored_rollouts"]==0
    verified=read(receipt)["audit"]
    assert observe(verified)==("COMPLETED","0:0")
    training=read(source)
    assert training["original_clean_only"] and training["coverage_step"]==8
    threshold,episodes,lifts=lift_threshold(read(signal.BASE/"verified_contact_readout.json"))
    _,official=base.evaluation.checked()
    cases=[r for r in official["cases"] if r["suite"]=="clean" or r["category"]=="Background Textures"]
    order=[r["case_id"] for r in cases]
    assert len(order)==60 and all(r["suite"]=="clean" for r in cases[:20])
    files=(Path(__file__),ROOT/"EVAL_GPU.sbatch",anchor.PLAN,base.PLAN,Path(retry.__file__),source,measured,receipt)
    p=dict(prior,utc=now(),full_cases=order,smoke_cases=[],arm_order=list(ARMS),hold_readout=str(source),
           transfer_audit=verified,lift_mean_z_threshold=threshold,calibration=dict(episodes=episodes,windows=lifts),
           close_commands_before_decision=6,max_changes_per_close_streak=1,draw_offsets=list(DRAW_OFFSETS),
           new_training_updates=0,fitted_on_plus=False,shared_writes=0,
           sources={str(f):sha(f) for f in files})
    del p["identity_sha256"]
    p["identity_sha256"]=digest(p)
    assert not PLAN.exists();write(PLAN,p)
    print(PLAN,p["identity_sha256"],threshold,episodes,lifts,flush=True)


def features(current,last,older,close_count):
    g=current[6]-current[7];g1=last[6]-last[7];g2=older[6]-older[7]
    return np.asarray([g,g-g1,g-g2,abs(current[6]+current[7]),np.linalg.norm(current[:3]-last[:3]),
                       current[2]-last[2],np.log1p(close_count)])


def choose(nominal,alternatives,threshold):
    eligible=[(i,v) for i,v in enumerate(alternatives) if (v[:4,6]<.5).all() and v[:4,2].mean()<threshold]
    if not eligible:
        return -1,nominal
    return min(eligible,key=lambda row:float(np.square(row[1][:4,:6]-nominal[:4,:6]).sum()))


class ContactPolicy(anchor.AnchoredPolicy):
    operating=None

    def reset(self):
        self.history=deque(maxlen=2)
        self.close_count=0
        self.used=False
        self.resamples=[]
        return {**super().reset(),"contact_history_cleared":True}

    def action(self,current,seed):
        decision_seed=seed+self.calls
        nominal=super().action(current,seed)
        result=nominal
        detector,threshold=self.operating
        if (self.arm!="native" and len(self.history)==2 and self.close_count>=6 and not self.used
            and (nominal[:4,6]<.5).all() and nominal[:4,2].mean()>=threshold):
            frames=features(current.proprio,self.history[-1],self.history[0],self.close_count)
            probability=float(expit(((frames-detector["center"])/detector["scale"])@detector["coefficient"]+detector["bias"]))
            if self.arm=="ungated_lift_resample" or probability<.5:
                options=[]
                assert self.runtime.video_offset==0
                start=perf_counter()
                try:
                    for shift in DRAW_OFFSETS[1:]:
                        self.runtime.video_offset=shift
                        options.append(self.runtime.predict_action(current,decision_seed))
                finally:
                    self.runtime.video_offset=0
                selected,result=choose(nominal,options,threshold)
                self.used=True
                self.resamples.append(dict(replan=self.calls-1,estimated_stable_grip=probability,choice=selected,
                    upward_before=float(nominal[:4,2].mean()),upward_executed=float(result[:4,2].mean()),new_draws=len(options),
                    additional_sampling_seconds=perf_counter()-start))
                write(self.dest/"contact_lift_actions.json",dict(arm=self.arm,events=self.resamples))
        self.history.append(current.proprio.copy())
        released=np.flatnonzero(result[:,6]>=.5)
        if len(released):
            self.close_count=len(result)-1-int(released[-1])
            self.used=False
        else:
            self.close_count+=len(result)
        return result


def score(shard):
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    assert p["arm_order"]==list(ARMS) and p["draw_offsets"]==list(DRAW_OFFSETS)
    assert len(p["full_cases"])==60 and observe(p["transfer_audit"])==("COMPLETED","0:0")
    _,strict=anchor.checked()
    model=read(p["hold_readout"])["fit_results"]["replan_history"]
    with (patch.multiple(anchor,ROOT=ROOT,checked=lambda:(p,strict),archived_triplets=lambda *x:([],None),
                         render=retry.renderer,anchor=retry.repeated_anchor,AnchoredPolicy=ContactPolicy),
          patch.multiple(base,ARMS=ARMS,run_trial=retry.action_trial),
          patch.object(ContactPolicy,"operating",(model,p["lift_mean_z_threshold"]))):
        anchor.score(shard)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_mutually_exclusive_group(required=True)
    sub.add_argument("--freeze",action="store_true");sub.add_argument("--shard",type=int,choices=range(3))
    args=parser.parse_args()
    freeze() if args.freeze else score(args.shard)
