"""Isolate physical-state-matched background effects across distinct grasps."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v250_background_pregrasp_replay import registered_score as geometry, render_and_score as old, snapshots


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
NATIVE = BASE.parent / "v365_camera_isolation/plan.json"
PHASES = ("first", "second")
LEAD = 16


def stages(trace):
    found = []
    for index, name in enumerate(trace["subjects"]):
        if not trace["movable"][index]:
            continue
        try:
            contact = snapshots.first_verified_contact(trace["samples"], index)
        except ValueError:
            continue
        found.append((contact, name))
    found.sort()
    if len(found) < 2:
        return None
    a, b = found[:2]
    if a[0] <= LEAD or b[0] - LEAD <= a[0]:
        return None
    phase = {}
    for label, (contact, name) in zip(PHASES, (a, b), strict=True):
        phase[label] = dict(contact=contact, target=name, frame=contact-LEAD)
    return phase


def freeze():
    assert not PLAN.exists()
    prior, native = snapshots.checked(), read(NATIVE)
    episodes, reasons = {}, {}
    for case, r in prior["episodes"].items():
        trace = read(r["trace"])
        phase = stages(trace)
        if phase is None:
            reasons[case] = "fewer than two distinct, separated registered contacts with complete lead"
            continue
        a, b = [phase[k] for k in PHASES]
        names = trace["subject_bodies"]
        goal = [i for i, g in enumerate(trace["goals"]) if names[g[1]] == a["target"]]
        assert goal
        phase["second"]["first_object_goals_true"] = all(trace["samples"][b["frame"]][-1][i] for i in goal)
        episodes[case] = dict(r, target=b["target"], contact_step=b["contact"],
                              frames=[a["frame"], b["frame"]], phases=phase,
                              score_seed=374000 + r["task"]*100 + r["init_id"])
    cases = {k: c for k, c in prior["matched_pairs"].items() if c in episodes}
    assert len(episodes)+len(reasons) == 20 and len(episodes) >= 10
    assert len(cases) == 2*len(episodes)
    files = (Path(__file__), BASE/"CPU.sbatch", BASE/"GPU.sbatch", snapshots.PLAN,
             Path(snapshots.__file__), Path(old.__file__), Path(geometry.__file__),
             NATIVE, old.starts.PLAN, old.starts.replay.PLAN)
    sources = {str(f): sha(f) for f in files}
    for r in episodes.values():
        for k in ("actions", "trace", "init", "initial", "bddl"):
            sources[r[k]] = prior["sources"][r[k]]
    p = dict(utc=now(), source_plan=prior["identity_sha256"], episodes=episodes,
             omitted_clean_cases=reasons, matched_pairs=cases, checkpoint=native["checkpoint"],
             fixture=native["fixture"], fixture_hashes=native["input_hashes"],
             before_verified_contact=LEAD, primary="paired stage change in first-four XYZ RMS against same-state clean",
             no_training=True, no_policy_rollouts=True, exhausted_development_cases_only=True, sources=sources)
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print("LOCKED_STAGE_DIAGNOSTIC",len(episodes),len(cases),flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert p["no_training"] and p["no_policy_rollouts"] and p["exhausted_development_cases_only"]
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def snapshot_stage():
    with patch.multiple(snapshots,BASE=BASE,checked=checked):
        snapshots.run()


def renderer(snap_job, suite, scratch):
    p = checked()
    slurm_done(snap_job)
    archive = read(BASE/f"CPU_{snap_job}/completed.json")
    assert archive["plan"]==p["identity_sha256"] and archive["new_scored_rollouts"]==0
    assert sha(archive["snapshot_file"])==archive["snapshot_sha256"]
    assert set(archive["rows"])==set(p["episodes"])
    probe = old.starts.checked()
    with (patch.multiple(old,BASE=BASE,inputs=lambda _: (p,p,probe,archive)),
          patch.object(snapshots,"LEADS",PHASES)):
        old.render(snap_job,suite,scratch)


def score(snap_job):
    import torch
    from v251_pregrasp_action_causality.diagnose import actions
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as actual
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
    from v325_temporal_background_causality.slots import INDICES
    from v363_shared_noise_flow.sensor_input_audit import observation
    from wrappers.models import CurrentObservation

    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(prefix="researcher_two_grasp_",dir="/tmp") as scratch:
        for suite in ("clean","plus"):
            subprocess.run([sys.executable,"-B","-u","-m","v374_second_object_background.replay",
                            "render",snap_job,suite,scratch],check=True)
        spec=gallery.checked()
        rt=actual.restored(out,p,spec["source_checkpoint"],spec)
        fingerprint=FrozenCheckpointFingerprint()
        state=fingerprint(rt.model)
        assert state==spec["source_checkpoint"]["fingerprint"]
        rt.model.eval().requires_grad_(False)
        fixture=p["fixture"]
        source=observation(fixture)
        assert source["hashes"]==p["fixture_hashes"]
        obs=CurrentObservation(*(source[k] for k in ("external","wrist","proprio","instruction")))
        action_file=Path(fixture["metadata"]).with_name("actions.npy")
        assert sha(action_file)==fixture["executed_action_array_sha256"]
        expected=np.load(action_file,allow_pickle=False)[:8].copy()
        expected[:,6]=expected[:,6]<0
        tags=("current_external","current_wrist","current_both","future_both")
        records, cache = [], {}
        probes=old.starts.checked()["cases"]
        with torch.no_grad():
            np.testing.assert_array_equal(actions(rt,obs,fixture["policy_seed"]),expected)
            for case,parent in p["matched_pairs"].items():
                ep=p["episodes"][parent]
                ins=probes[case]["actual"]["instruction"]
                assert probes[parent]["actual"]["instruction"]==ins
                a,b=[read(out/suite/f"{key}.json") for suite,key in (("clean",parent),("plus",case))]
                assert all(x["start_exact"] and x["baseline"]==parent
                           and x["command_source_sha256"]==p["sources"][ep["actions"]]
                           for x in (a,b))
                phases={}
                with (np.load(Path(scratch)/f"{parent}.npz",allow_pickle=False) as u,
                      np.load(Path(scratch)/f"{case}.npz",allow_pickle=False) as v):
                    for phase in PHASES:
                        x,y=[r["frames"][phase] for r in (a,b)]
                        assert x["frame"]==ep["phases"][phase]["frame"]
                        assert all(x[k]==y[k] for k in ("frame","exact_physics_hash","archive_state_hash","proprio"))
                        assert x["rgb"]!=y["rgb"]
                        geometry.check_arrays(u,phase,x)
                        geometry.check_arrays(v,phase,y)
                        left,right=(CurrentObservation(*(z[f"{phase}_{k}"] for k in ("image","wrist","pose")),ins)
                                    for z in (u,v))
                        seed=ep["score_seed"]
                        key=(parent,phase)
                        if key not in cache:
                            memory=actual.memory(rt,left,seed)
                            cache[key]=(memory,actual.action(rt,left,seed,memory))
                        cm,clean=cache[key]
                        shifted=actual.memory(rt,right,seed)
                        plans={"clean":clean.tolist(),"background":actual.action(rt,right,seed,shifted).tolist()}
                        all_clean=actual.action(rt,right,seed,cm)
                        np.testing.assert_array_equal(all_clean,clean)
                        for tag in tags:
                            restored=actual.swap(cm,shifted,INDICES[tag])
                            plans[tag]=actual.action(rt,right,seed,restored).tolist()
                        phases[phase]=dict(frame=x["frame"],physics=x["exact_physics_hash"],seed=seed,
                                           clean_rgb=x["rgb"],background_rgb=y["rgb"],
                                           second_object_geometry=dict(wrist_camera_exact=x["cameras"]==y["cameras"]
                                               or bool(np.array_equal(u[f"{phase}_cameras"][1],v[f"{phase}_cameras"][1])),
                                               wrist_mask_exact=bool(np.array_equal(u[f"{phase}_masks"][1],v[f"{phase}_masks"][1]))),
                                           plans=plans)
                records.append(dict(case=case,clean=parent,task=ep["task"],phases=phases))
                if len(records)%8==0:
                    print("FROZEN_STAGE_PAIRS",len(records),flush=True)
        cache.clear()
        assert fingerprint(rt.model)==state
    assert not Path(scratch).exists()
    sources={str(f):sha(f) for f in (*out.glob("clean/*.json"),*out.glob("plus/*.json"))}
    assert len(records)==len(p["matched_pairs"]) and len(sources)==len(records)+len(p["episodes"])
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],snapshot=snap_job,rows=records,
                                    sources=sources,fixture_exact=True,models_frozen=True,images_retained=False,
                                    optimizer_updates=0,scored_rollouts=0))


def audit(job):
    slurm_done(job)
    p=checked()
    source=BASE/f"GPU_{job}/completed.json"
    d=read(source)
    assert d["plan"]==p["identity_sha256"] and d["fixture_exact"] and d["models_frozen"] and not d["images_retained"]
    assert d["optimizer_updates"]==d["scored_rollouts"]==0 and all(sha(f)==h for f,h in d["sources"].items())
    assert {r["case"]:r["clean"] for r in d["rows"]}==p["matched_pairs"]
    first_placed={k:r["phases"]["second"]["first_object_goals_true"] for k,r in p["episodes"].items()}
    per_case=[]
    for row in d["rows"]:
        deltas={}
        ep=p["episodes"][row["clean"]]
        assert row["task"]==ep["task"]
        for phase in PHASES:
            a=row["phases"][phase]
            assert a["frame"]==ep["phases"][phase]["frame"] and a["seed"]==ep["score_seed"]
            base=np.asarray(a["plans"]["clean"])[:4,:3]
            assert base.shape==(4,3)
            deltas[phase]={k:float(np.mean((np.asarray(x)[:4,:3]-base)**2)**.5)
                           for k,x in a["plans"].items() if k!="clean"}
        per_case.append(dict(case=row["case"],clean=row["clean"],task=row["task"],error=deltas))
    table={}
    for arm in per_case[0]["error"]["first"]:
        by_task=defaultdict(list)
        for r in per_case:
            by_task[r["task"]].append(r["error"]["second"][arm]-r["error"]["first"][arm])
        d_task=np.array([mean(x) for x in by_task.values()])
        rng=np.random.default_rng(374)
        samples=d_task[rng.integers(0,len(d_task),(10000,len(d_task)))].mean(1)
        table[arm]=dict(first_median=median(r["error"]["first"][arm] for r in per_case),
            second_median=median(r["error"]["second"][arm] for r in per_case),
            second_minus_first_task_mean=float(d_task.mean()),descriptive_task95=np.quantile(samples,[.025,.975]).tolist())
    result=dict(utc=now(),job=job,source_sha256=sha(source),plan=p["identity_sha256"],
                paired_cases=len(per_case),clean_trajectories=len(p["episodes"]),
                second_window_first_object_goals_already_satisfied=sum(first_placed.values()),metrics=table,rows=per_case)
    write(BASE/"verified.json",result)
    print(table,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","snapshots","score","render","audit"))
    cli.add_argument("arguments",nargs="*")
    args=cli.parse_args()
    {"freeze":freeze,"snapshots":snapshot_stage,"score":score,"render":renderer,"audit":audit}[args.stage](*args.arguments)
