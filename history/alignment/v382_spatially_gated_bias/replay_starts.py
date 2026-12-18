"""Replay the fixed first observation with native, ungated, and gated actions."""

from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v375_current_spatial_envelope import spatial
from v378_state_conditioned_memory import condition
from v380_multiband_state_memory import development as full, operators as bands

from . import operators, screen


BASE = screen.BASE
PLAN = BASE / "first_action_plan.json"
ANCHOR = BASE.parent / "v184_query_free_wrist_policy/development"
COMPLETED = full.BASE / "complete_independent_20261122.json"


def freeze():
    assert not PLAN.exists()
    gated = screen.checked()
    review = read(BASE/"verified.json")
    assert review["plan"]==gated["identity_sha256"] and review["plus_inputs"]==review["optimizer_updates"]==0
    assert review["fit_sha256"]==gated["fit_sha256"]==sha(review["fit"])
    bank = read(COMPLETED)
    assert bank["complete_development"] and bank["actual_completed"]==140
    refs = sorted(ANCHOR.glob("verified_shard*.json"))
    records = [r for p in refs for r in read(p)["rows"]]
    assert len(records)==140 and [r["case_id"] for r in records]==[r["case"] for r in bank["rows"]]
    assert len({r["checkpoint_sha256"] for r in records})==1 and records[0]["checkpoint_sha256"]==gated["checkpoint"]
    inputs = (Path(__file__), BASE/"START_GPU.sbatch", BASE/"START_AUDIT.sbatch",
              COMPLETED, screen.PLAN, Path(operators.__file__), BASE/"verified.json", *refs)
    plan = dict(utc=now(),checkpoint=gated["checkpoint"],fit=review["fit"],fit_sha256=review["fit_sha256"],
                reference_files=list(map(str,refs)),cases=[r["case_id"] for r in records],
                primary="same trial initial actions; gate vs identical ungated bank and native",
                scope="exposed development only, frozen first actions; no new closed-loop results",
                optimizer_updates=0,sources={str(p):sha(p) for p in inputs})
    plan["identity_sha256"] = digest(plan)
    write(PLAN,plan)
    print("LOCKED_FIRST_ACTION_REPLAY",plan["identity_sha256"],flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def distance(a,b):
    return float(np.square(np.asarray(a,dtype=np.float64)[:4,:3]-np.asarray(b)[:4,:3]).mean()**.5)


@torch.no_grad()
def run():
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
    from v369_local_background_memory.probe import archived

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p,spec = checked(),gallery.checked()
    assert sha(p["fit"])==p["fit_sha256"]
    original = [r for f in p["reference_files"] for r in read(f)["rows"]]
    scores = {r["case"]:r for r in read(COMPLETED)["rows"]}
    out = BASE/f"START_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = native.restored(out,p,spec["source_checkpoint"],spec)
    stamp = FrozenCheckpointFingerprint()
    before = stamp(rt.model)
    assert before==spec["source_checkpoint"]["fingerprint"]
    rt.model.eval().requires_grad_(False)
    bank = condition.load(p["fit"],"cuda")
    modes = bands.basis("cuda")
    root = full.OUT/full.ARM/"private_rollouts/rollouts"
    rows,clean = [],{}
    for row in original:
        case = row["case_id"]
        current,expected,state = archived(row)
        seed = row["policy_seed"]
        mem = native.memory(rt,current,seed)
        action = native.action(rt,current,seed,mem)
        np.testing.assert_array_equal(action,expected)
        step = scores[case]
        folder = root/row["suite"]/case
        command = folder/"actions.npy"
        assert sha(command)==step["actions_sha256"]
        guaranteed = np.load(command,allow_pickle=False)[:8].copy()
        guaranteed[:,6] = guaranteed[:,6]<0
        trace = folder/"spatial_envelope_trace.jsonl"
        assert sha(trace)==step["trace_sha256"]
        with trace.open() as f:
            prior = json.loads(f.readline())
        assert prior["chunk"]==0 and prior["fit_sha256"]==p["fit_sha256"] and prior["policy_seed"]==seed
        coeff = spatial.project(mem,modes)
        bank_row = bank[current.instruction]
        old,counts0,support0 = bands.transform(mem,modes,coeff,bank_row,current.proprio)
        new,counts1,support1 = operators.transform(mem,modes,coeff,bank_row,current.proprio)
        assert support0 == support1 == prior["state_supported"] and counts0 == prior["edited_band_layer_views"]
        assert counts1[1:]==counts0[1:] and counts1[0]<=counts0[0]
        y = native.action(rt,current,seed,old) if any(counts0) else action
        np.testing.assert_array_equal(y,guaranteed)
        z = native.action(rt,current,seed,new) if any(counts1) else action
        k = row["task_index"],row["init_state_id"]
        if row["suite"]=="clean":
            clean[k] = (state,action,current.instruction)
        ref_state,ref_action,instruction = clean[k]
        matched = bool(np.array_equal(ref_state,state)) and current.instruction==instruction
        errors = [distance(a,ref_action) for a in (action,y,z)] if matched else None
        rows.append(dict(case=case,category=row["category"],task=row["task_index"],source_seed=seed,
                         original_counts=counts0,gated_counts=counts1,physical_clean_match=matched,
                         ungated_matches_native=bool(np.array_equal(y,action)),
                         gated_matches_native=bool(np.array_equal(z,action)),
                         differs_from_ungated=not np.array_equal(z,y),errors=errors,
                         first_four_gated_vs_ungated=distance(z,y)))
        if len(rows)%20==0:
            print("FIRST_ACTIONS_REPLAYED",len(rows),flush=True)
    assert stamp(rt.model)==before and [r["case"] for r in rows]==p["cases"]
    write(out/"completed.json",dict(utc=now(),node=node["NodeList"],frozen=True,optimizer_updates=0,
                                    new_rollouts=0,native_and_ungated_exact=True,
                                    plan=p["identity_sha256"],rows=rows))


def audit(job):
    slurm_done(job)
    p = checked()
    source = BASE/f"START_GPU_{job}/completed.json"
    output = read(source)
    assert output["frozen"] and output["native_and_ungated_exact"]
    assert output["optimizer_updates"]==output["new_rollouts"]==0 and output["plan"]==p["identity_sha256"]
    assert [r["case"] for r in output["rows"]]==p["cases"]
    groups = defaultdict(list)
    for r in output["rows"]:
        assert r["gated_counts"][1:]==r["original_counts"][1:] and r["gated_counts"][0]<=r["original_counts"][0]
        groups[r["category"]].append(r)
    summary = {}
    for name,rows in groups.items():
        paired = [r["errors"] for r in rows if r["physical_clean_match"]]
        summary[name] = dict(cases=len(rows),gating_changes=sum(r["differs_from_ungated"] for r in rows),
                             matched_clean_physics=len(paired),
                             ungated_native_exact=sum(r["ungated_matches_native"] for r in rows),
                             gated_native_exact=sum(r["gated_matches_native"] for r in rows),
                             median_first_four_vs_clean=np.median(paired,axis=0).tolist() if paired else None,
                             errors_order=("native","ungated","gated"))
    motivation = read(screen.EVIDENCE)
    cases = {r["case"] for r in motivation["rows"]}
    record = dict(utc=now(),job=job,plan=p["identity_sha256"],source_sha256=sha(source),
                  groups=summary,motivating_cases=[r for r in output["rows"] if r["case"] in cases],
                  new_rollouts=0,optimizer_updates=0)
    write(BASE/"first_action_verified.json",record)
    print(record,flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","run","audit"))
    parser.add_argument("args",nargs="*")
    a = parser.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[a.mode](*a.args)
