"""Test release-feature generalization to original demonstrations with censored endings."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v276_expert_release_waypoint import readout
from v283_terminal_expert_release import audit as terminal


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
TARGETS = BASE/"clean_targets.json"
RESULT = BASE/"verified.json"


def freeze():
    assert not PLAN.exists() and not TARGETS.exists()
    qualification = (terminal.BASE/"submission.txt").read_text().strip()
    slurm_done(qualification)
    term=read(terminal.RESULT)
    assert term["plan"]==read(terminal.PLAN)["identity_sha256"] and term["new_policy_rollouts"]==0
    old_plan = readout.checked()
    old_native_id,old_audit_id=(readout.BASE/"submission.txt").read_text().splitlines()[-2:]
    for job in (old_native_id,old_audit_id):
        slurm_done(job)
    old_raw = readout.BASE/f"GPU_{old_native_id}/completed.json"
    independent = readout.BASE/"verified.json"
    assert read(independent)["extraction"]==sha(old_raw)
    fields=(Path(__file__),Path(readout.__file__),terminal.PLAN,terminal.RESULT,readout.PLAN,readout.LABELS,
            old_raw,independent,BASE/"PROBE_GPU.sbatch",BASE/"AUDIT_CPU.sbatch")
    p=dict(utc=now(),raw_clean_only=True,teacher_only_target=True,source_checkpoint=old_plan["source_checkpoint"],
           checkpoint_plan=old_plan["checkpoint_plan"],source_archive=str(old_raw),leads=readout.LEADS,
           source_sha256={str(f):sha(f) for f in fields},
           rule="Compare historical-only and mixture-trained decoders at the same regularization on both independent validation cohorts",
           fit_scope="Only the original training split; validation is separated by demonstration",
           units="3D expert gripper release vector; no true object displacement or policy movement implied")
    p["identity_sha256"]=digest(p)
    rows=term["possible_new_targets"]
    assert Counter(r["window"]["split"] for r in rows)=={"train":255,"validation":53}
    key=lambda r: (r["window"]["episode_index"],r["window"]["frame"])
    assert len({key(x) for x in rows})==308
    assert not {key(x) for x in rows} & {key(x) for x in read(readout.LABELS)["rows"]}
    write(PLAN,p)
    write(TARGETS,dict(utc=now(),plan=p["identity_sha256"],original_clean_only=True,rows=rows))
    print(p["identity_sha256"],flush=True)


def compute(sets):
    options=("proprio","native","native_reordered","dinov2","dinov2_reordered")
    regular, terminal_train=sets["train"],sets["terminal_train"]
    held=dict(standard=sets["validation"],terminal=sets["terminal_validation"])
    recipes={"standard_only":regular,"with_terminal":regular+terminal_train}
    predicts={}
    for situation,selection in recipes.items():
        y=np.asarray([r["target_m"] for r in selection])
        n=np.asarray([r["window"]["episode_index"] for r in selection])
        weights=readout.weight_by_episode(n)
        for name in options:
            coef=readout.ridge(readout.features(selection,name),y,weights,readout.PENALTY)
            for val,indices in held.items():
                pred=readout.predict(readout.features(indices,name),coef)
                predicts[val,situation,name]=pred
    stats={}
    predictions={}
    for key,items in held.items():
        rtruth=np.asarray([r["target_m"] for r in items])
        error={order:{arm:1000*np.linalg.norm(predicts[key,order,arm]-rtruth,axis=-1) for arm in options} for order in recipes}
        episode=np.asarray([r["window"]["episode_index"] for r in items])
        groups=np.unique(episode)
        bootstrap=np.random.default_rng(28601).integers(0,len(groups),(10000,len(groups)))
        means={p:{arm:np.asarray([np.mean(e[episode==n]) for n in groups]) for arm,e in a.items()} for p,a in error.items()}
        distance=lambda a,b: np.quantile((a-b)[bootstrap].mean(axis=1),[.025,.975]).tolist()
        stats[key]=dict(windows=len(items),episodes=len(groups),tasks=len({r["window"]["task_index"] for r in items}),
                        mae_mm={k:{n:float(x.mean()) for n,x in a.items()} for k,a in means.items()},
                        orig_native_vs_proprio_ci=distance(means["standard_only"]["native"],means["standard_only"]["proprio"]),
                        orig_native_vs_reordered_ci=distance(means["standard_only"]["native"],means["standard_only"]["native_reordered"]),
                        mixed_vs_original_native_ci=distance(means["with_terminal"]["native"],means["standard_only"]["native"]))
        predictions[key]=[dict(window=r["window"],target=r["target_m"],errors_mm={mode:{k:float(x[i]) for k,x in obj.items()}
                for mode,obj in error.items()}) for i,r in enumerate(items)]
    return stats,predictions


def audit(job):
    slurm_done(job)
    with patch.multiple(readout,BASE=BASE,PLAN=PLAN,LABELS=TARGETS):
        p=readout.checked()
    out=BASE/f"GPU_{job}/completed.json"
    proof=read(out)
    old=read(p["source_archive"])
    assert proof["plan"]==p["identity_sha256"] and proof["labels"]==sha(TARGETS)
    assert proof["checkpoint"]==old["checkpoint"]==p["source_checkpoint"]["receipt"]["sha256"]
    assert proof["optimizer_updates"]==proof["new_policy_rollouts"]==0
    for item,target in zip(proof["rows"],read(TARGETS)["rows"],strict=True):
        assert all(item[k]==v for k,v in target.items())
    data={prefix+kind:[r for r in obj["rows"] if r["window"]["split"]==kind]
          for prefix,obj in (("",old),("terminal_",proof)) for kind in ("train","validation")}
    read_ep=lambda rows:{a["window"]["episode_index"] for a in rows}
    assert not (read_ep(data["train"]+data["terminal_train"]) & read_ep(data["validation"]+data["terminal_validation"]))
    assert [len(data[k]) for k in ("train","validation","terminal_train","terminal_validation")]==[470,103,255,53]
    result,predictions=compute(data)
    write(RESULT,dict(utc=now(),status="completed",plan=p["identity_sha256"],source=sha(out),
           stats=result,predictions=predictions,new_policy_rollouts=0))
    print(result,flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("freeze","extract","audit"))
    a.add_argument("job",nargs="?")
    args=a.parse_args()
    if args.stage=="freeze":
        freeze()
    elif args.stage=="extract":
        with patch.multiple(readout,BASE=BASE,PLAN=PLAN,LABELS=TARGETS):
            readout.extract()
    else:
        audit(args.job)
