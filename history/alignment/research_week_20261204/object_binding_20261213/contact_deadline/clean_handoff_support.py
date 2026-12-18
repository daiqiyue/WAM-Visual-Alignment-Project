"""Audit companion placement training labels using the verified clean release registry."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

from continue_native import HERE, ROOT, filehash, read, write

SOURCE=HERE.parents[1]/"placement_pose_retrieval/terminal_CPU_7588782/verified.json"
GOALS={
    0:("porcelain_mug_1","white_yellow_mug_1"),
    1:("porcelain_mug_1","chocolate_pudding_1"),
}
WINDOW=24


def audit():
    labels=read(SOURCE)
    lock=SOURCE.parents[1]/"terminal_lock_v2.json"
    split_path=ROOT/"dataset_split_v3.json"
    split=read(split_path)["episodes"]
    train={r["episode_index"]:r for r in split if r["split"]=="train"}
    assert labels["lock"]==filehash(lock)
    assert all(filehash(Path(p))==h for p,h in labels["sources"].items())
    assert labels["new_policy_rollouts"]==labels["plus_inputs"]==0
    assert len(train)==len(labels["rows"])==308
    assert {r["episode"] for r in labels["rows"]}==train.keys()
    rows=[]
    for row in labels["rows"]:
        task,episode=row["task"],row["episode"]
        assert train[episode]["task_index"]==task
        if task not in GOALS:
            continue
        first_name,companion_name=GOALS[task]
        first,other=None,None
        for event in row["qualifying"]:
            name=event["goal"][1]
            if name not in (first_name,companion_name):
                continue
            check=event["release_raw_index"]
            assert check==event["phase"]+1
            assert check<=event["first_sustained_support"]<=event["last_support_checked"]<row["recorded_frames"]+1
            record=dict(goal=event["goal"],release=check,earliest_support=event["first_sustained_support"],
                        last_support=event["last_support_checked"],category=event["category"])
            if name==first_name:
                assert first is None
                first=record
            else:
                assert other is None
                other=record
        rows.append(dict(task=task,episode=episode,first=first,companion=other))
    summary={}
    for task in GOALS:
        values=[r for r in rows if r["task"]==task]
        jointly=[r for r in values if r["first"] is not None and r["companion"] is not None]
        times=[r["companion"]["release"]-r["first"]["release"] for r in jointly]
        summary[task]=dict(total_train_episodes=len(values),
                           first_qualifies=sum(r["first"] is not None for r in values),
                           companion_qualifies=sum(r["companion"] is not None for r in values),
                           joint_qualifies=len(jointly),
                           has_companion_release_after_handoff=sum(t>=WINDOW for t in times),
                           joint_median_gap=median(times) if times else None,
                           companion_short_tail=sum(r["companion"]["category"]=="short_recorded_tail"
                                                    for r in values if r["companion"] is not None))
    return dict(summary=summary,rows=rows,source=str(SOURCE),source_sha256=filehash(SOURCE),
                original_split=str(split_path),original_split_sha256=filehash(split_path),extra_training=0,
                plus_inputs=0,window=WINDOW,
                label_scope="registered terminal placement labels with bilateral contact qualification")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"clean_handoff_support.json")
    args=parser.parse_args()
    result=audit()
    write(args.out,result)
    print(json.dumps(result["summary"],indent=2))
