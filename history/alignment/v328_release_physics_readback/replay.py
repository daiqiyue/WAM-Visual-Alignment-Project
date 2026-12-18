"""Recover physical stages for release alignment's score disagreements."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import os
import sys

from v33.common import ROOT,digest,now,sha,write
from v110_key_selected_evaluation.dispatch_ood import observe
from v121_adapter_interpolation import evaluation as reference
from v224_pose_surface_prior.paired_progress import IDENTITY,NATIVE,load_proofs
from v227_clean_metric_geometry.depth import read
from v291_refresh_failure_physics import replay as physical
from v291_refresh_failure_physics.goal_readback import trace as goals
from v309_clean_fixture_label_pool.labels import slurm


BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
SOURCE=BASE.parent/"v285_release_policy/development"
OLDER=BASE.parent/"v306_object_alignment_replay/verified.json"


def freeze():
    dispatch=read(SOURCE/"dispatch.json"); assert observe(dispatch["cpu_job"])==("COMPLETED","0:0")
    _,protocol=reference.checked()
    native,base,nb=load_proofs(NATIVE); candidate,agent,ns=load_proofs(SOURCE)
    assert base["protocol"]==agent["protocol"]==protocol["identity_sha256"]
    assert native.keys()==candidate.keys() and len(native)==140
    fixed=read(SOURCE/"matched_results.json"); assert fixed["protocol"]==protocol["identity_sha256"]
    assert fixed["metrics"]["matched"]["OOD"]["gains"]==fixed["metrics"]["matched"]["OOD"]["regressions"]==4
    old={r["case_id"]:r for r in read(OLDER)["rows"]}
    target_plan=physical.target_anchor.PLAN
    targets=read(target_plan)["cases"]
    files={Path(__file__),BASE/"CPU.sbatch",Path(physical.__file__),Path(sys.modules[goals.__module__].__file__),
           SOURCE/"dispatch.json", SOURCE/"matched_results.json",reference.MANIFEST,target_plan,OLDER}
    rows={}
    for case in protocol["cases"]:
        cid=case["case_id"]; a,b=native[cid],candidate[cid]
        assert all(a[k]==b[k] for k in IDENTITY)
        if a["suite"]!="plus" or a["success"]==b["success"]:
            continue
        t,i=case["task_index"],case["spec"]["init_state_id"]
        label=targets[f"clean_t{t:02d}_i{i:02d}"]
        paths={}
        for arm,r in (("native",a),("release",b)):
            meta=Path(r["metadata"]); assert sha(meta)==r["metadata_sha256"]
            paths[arm]=physical.artifact(meta.parent,bool(r["success"]),r["steps"],r["executed_action_array_sha256"],case)
            files.update(meta.parent/n for n in ("metadata.json","actions.npy","initial_sim_state.npy","raw_initial_state_guard.json","canonical_start_guard.json"))
        reused=None
        if cid in old:
            previous=old[cid]["arms"]["native_15k"]["event"]
            assert previous["action_sha256"]==paths["native"]["action_sha256"] and sha(previous["trace"])==previous["sha256"]
            reused=previous;files.add(Path(previous["trace"]))
        rows[cid]=dict(case=case,bddl=label["bddl"],initial=label["init"],target=label["target"],records=paths,reused_native=reused)
        files.update(map(Path,(label["bddl"],label["init"],case["canonical_start_reference"])))
    assert len(rows)==8 and sum(r["reused_native"] is not None for r in rows.values())==4
    p=dict(utc=now(),rows=rows,source_sha256={**nb,**ns,**{str(f):sha(f) for f in files}},no_policy_rollouts=True,no_fit=True)
    p["identity_sha256"]=digest(p); assert not PLAN.exists();write(PLAN,p)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["source_sha256"].items())
    return p


def run(part):
    from simulator_logging import prepare_simulator_logging

    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    p=checked(); out=BASE/f"CPU_{os.environ['SLURM_JOB_ID']}_{part}";out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"]=str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(physical.VENDOR));prepare_simulator_logging(out)
    rows={}
    for cid in sorted(p["rows"])[int(part)::2]:
        entry=p["rows"][cid]; arms={}
        for arm,record in entry["records"].items():
            event=entry["reused_native"] if arm=="native" else None
            reused=event is not None
            if event is None:
                trace=out/f"{cid}_{arm}.json"
                event=physical.simulate(entry,record,trace)
                event=dict(event,trace=str(trace),sha256=sha(trace))
            outcome=goals(event,entry["target"])
            assert outcome["all_at_stop"]==record["score"]
            arms[arm]=dict(event=event,goals=outcome,success=record["score"],reused=reused)
        rows[cid]=arms
        print("RELEASE_PHYSICS",cid,[(k,a["event"]["sustained_bilateral"],a["event"]["moved_2cm"]) for k,a in arms.items()],flush=True)
    write(out/"completed.json",dict(plan=p["identity_sha256"],part=int(part),rows=rows,no_new_rollouts=True))


def audit(job):
    p=checked(); tasks=slurm(job);assert tasks.keys()=={0,1}
    files={};rows={}
    for part,j in tasks.items():
        path=BASE/f"CPU_{j}_{part}/completed.json"; done=read(path)
        assert done["plan"]==p["identity_sha256"] and done["no_new_rollouts"]
        assert sorted(done["rows"])==sorted(p["rows"])[part::2]
        rows.update(done["rows"]);files[str(path)]=sha(path)
    totals={"native":Counter(),"release":Counter()}
    for cid,b in rows.items():
        failed,={k for k,a in b.items() if not a["success"]}
        f=b[failed];g=f["event"]
        assert sha(g["trace"])==g["sha256"]
        totals[failed].update(failures=1,no_contact=g["first_contact"] is None,no_stable_grasp=g["sustained_bilateral"] is None,
            no_2cm_move=g["moved_2cm"] is None,target_goal_attained=f["goals"]["target_goal_ever"] is True)
        assert p["rows"][cid]["records"][failed]["score"] is False
    dest=BASE/"verified.json";assert not dest.exists()
    write(dest,dict(utc=now(),plan=p["identity_sha256"],pairs=len(rows),sources=files,failures=totals,
                    reused=sum(r["native"]["reused"] for r in rows.values()),new_policy_rollouts=0,rows=rows))
    print(totals,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("stage",choices=("freeze","run","audit"));p.add_argument("args",nargs="*")
    a=p.parse_args();{"freeze":freeze,"run":run,"audit":audit}[a.stage](*a.args)
