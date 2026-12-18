"""Build observed goal and censored persistence targets for original training frames."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from continue_native import HERE, ROOT, filehash, read, write

HORIZONS=(2,8,24)
PACKET=8


def unpack(runs,n):
    state=np.full((n,3),-1,dtype=np.int8)
    cursor=1
    for begin,end,qualified,goal,contact in runs:
        assert begin==cursor and begin<end<=n+1
        assert qualified in (0,1) and goal in (0,1) and contact in range(4)
        state[begin-1:end-1]=(qualified,goal,contact)
        cursor=end
    assert cursor==n+1 and (state>=0).all()
    return state


def persistence(states,t,horizon):
    """Observe a failure when it is recorded, and censor an unobserved tail."""
    good,goal,contact=states[t]
    if not good or not goal or contact:
        return None
    span=states[t:t+horizon]
    real=span[span[:,0]==1]
    if np.any((real[:,1]==0)|(real[:,2]!=0)):
        return False
    return True if len(real)==horizon else None


def check_cases():
    retained=np.array([[1,1,0],[1,1,0],[1,1,0]])
    assert persistence(retained,0,2) is True and persistence(retained,0,8) is None
    later_touch=np.array([[1,1,0],[0,0,0],[1,1,3]])
    assert persistence(later_touch,0,8) is False and persistence(later_touch,2,2) is None


def collect(cup_job,panel_job):
    split=read(ROOT/"dataset_split_v3.json")["episodes"]
    train={r["episode_index"]:r for r in split if r["split"]=="train"}
    assert len(train)==308
    files={}
    for task in range(10):
        if task<=1:
            path=HERE/f"phase_intervals_{cup_job}_{task}.json"
            lock=HERE/"clean_phase_cup_intervals_lock.json"
        else:
            path=HERE/f"phase_panel_{panel_job}_{task}.json"
            lock=HERE/"clean_phase_panel_lock.json"
        raw=read(path)
        assert raw["plan"]==filehash(lock) and raw["task"]==task and raw["plus_inputs"]==0
        assert raw["new_policy_rollouts"]==0
        files[str(path)]=filehash(path)
        for row in raw["rows"]:
            assert row["task"]==task and train[row["episode"]]["task_index"]==task
            yield row,files


def run(cup_job,panel_job,output,receipt):
    check_cases()
    weights={}
    counts=Counter()
    prior={}
    seen=set()
    sample_count=0
    with output.open("xb") as compressed,gzip.GzipFile(filename="",mode="wb",mtime=0,fileobj=compressed) as outf:
        for row,sources in collect(cup_job,panel_job):
            episode=row["episode"]
            assert episode not in seen
            seen.add(episode)
            n=row["sampled_frames"]
            groups=[]
            for event in row["events"]:
                states=unpack(event["runs"],n)
                for t in range(0,n,PACKET):
                    good,goal,contact=states[t]
                    if not good:
                        continue
                    target={str(h):persistence(states,t,h) for h in HORIZONS}
                    active=bool(goal and not contact)
                    record=dict(task=row["task"],episode=episode,raw_state_frame=t+1,
                                original_observation_index=t,goal=event["goal"],attained=bool(goal),
                                finger_contact_bits=int(contact),at_risk_for_detached_persistence=active,
                                persistence=target)
                    groups.append(record)
                    for h,label in target.items():
                        key="not_at_risk" if not active else "censored" if label is None else "kept" if label else "lost"
                        counts[(h,key)]+=1
                    prior[(row["task"],"/".join(event["goal"]),bool(goal))]=prior.get(
                        (row["task"],"/".join(event["goal"]),bool(goal)),0)+1
            weights[episode]=len(groups)
            for record in groups:
                encoded=dict(record,episode_weight=1/len(groups))
                outf.write((json.dumps(encoded,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode())
            sample_count+=len(groups)
    assert len(seen)==308
    write(receipt,dict(
        training_episodes_verified=len(seen),episodes_with_targets=sum(n>0 for n in weights.values()),
        per_episode_interval=PACKET,samples=sample_count,horizons=list(HORIZONS),
        counts={f"{h}/{k}":n for (h,k),n in sorted(counts.items())},
        per_role=[dict(task=t,goal=g,attained=a,labels=n) for (t,g,a),n in sorted(prior.items())],
        file=str(output.resolve()),file_sha256=filehash(output),sources=sources,
        training_split="original clean only",weights_trained=0,plus_inputs=0,validation_inputs=0,
        censoring="null is unknown when currently detached; otherwise the persistence head is not at risk",
    ))
    print("Decision-time supervision",sample_count,"current observations and goal-role pairs",
          sum(n>0 for n in weights.values()),"episodes")
    for key,n in sorted(counts.items()):
        print(key,n)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--cup-job",type=int,required=True)
    parser.add_argument("--panel-job",type=int,required=True)
    parser.add_argument("--out",type=Path,default=HERE/"clean_phase_supervision.jsonl.gz")
    parser.add_argument("--receipt",type=Path,default=HERE/"clean_phase_supervision_receipt.json")
    opt=parser.parse_args()
    run(opt.cup_job,opt.panel_job,opt.out,opt.receipt)
