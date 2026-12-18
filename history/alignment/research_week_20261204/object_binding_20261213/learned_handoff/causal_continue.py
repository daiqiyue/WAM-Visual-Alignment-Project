"""Apply each matched gate to observations rendered on the same policy allocation."""
from argparse import ArgumentParser
from pathlib import Path
import os
import random
from tempfile import TemporaryDirectory

import numpy as np

from continue_native import filehash, read, restore_runtime, write
from gate import FrozenGate, HERE, MAX_STEPS, pick_switch
from restart_registry import SOURCE_ARCHIVE
from run import LOCK, RESULTS, loaded_rows, matched_parity, run_request, spawn_worker, write_row

CONTROL_LOCK = HERE / "continuation_lock.json"
ARMS = ("pose", "visual")


def decisions(trace, plan):
    return {a: pick_switch(trace["samples"], a, plan["thresholds"][a]["threshold"]) for a in ARMS}


def branch(case, arm, cut, fixed, policy, pipe, output):
    if cut is None and (fixed["success"] or fixed["steps"] == MAX_STEPS):
        return dict(fixed, reuse="archive", condition=arm, samples=[])
    import torch

    reset = policy.reset()
    assert reset["counter"] == reset["reference_cache_entries_after"] == 0
    random.seed(7)
    torch.manual_seed(7)
    indexed = {point["step"]: point for point in fixed["samples"]}
    point = indexed.get(cut)
    expected = point["obs"] if point else None
    print("CONTINUE", case, arm, cut, flush=True)
    record, actions = run_request(pipe, (case,arm,"original",cut,expected), policy=policy)
    if cut is not None:
        assert record["execution_cut"] == cut and record["actual_intervention_observation"] == expected, (
            case,arm,record["actual_intervention_observation"],expected)
    np.save(output/f"{case}-{arm}.npy", actions)
    return dict(record, reset=reset, trigger_point=point)


def evaluate(slot, reference, prior):
    import torch
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    allocated = live_allocation()
    control = read(CONTROL_LOCK)
    assert filehash(LOCK) == control["probe_lock"]
    plan = read(LOCK)
    assert all(filehash(p) == h for p,h in (control["sources"]|plan["sources"]).items())
    assert filehash(SOURCE_ARCHIVE) == plan["archive_sha256"] and plan["protected_cases_read"] == 0
    selection = plan["pilot"] if slot == "pilot" else plan["case_groups"][int(slot)]
    cases = {k:plan["cases"][k] for k in selection}
    outside = loaded_rows(reference, mode="probe")
    reusing = loaded_rows(prior, mode="continue")
    out = RESULTS/f"causal_{allocated['JobId']}"
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR","/tmp")) as tmp:
        temp = Path(tmp)
        gate = FrozenGate(plan)
        parity = matched_parity(gate,plan["parity"])
        write(out/"feature_parity.json",parity)
        policy,fp = restore_runtime(plan,temp/"runtime")
        with spawn_worker(temp,cases) as pipe:
            for case in selection:
                if case in reusing:
                    continue
                print("REPLAY",case, flush=True)
                fixed, _ = run_request(pipe,(case,"probe","original",None,None),gate=gate)
                cuts = decisions(fixed,plan)
                if case in outside:
                    other_cuts = decisions(outside[case]["branches"]["original"],plan)
                else:
                    other_cuts = None
                arms = {"pose":branch(case,"pose",cuts["pose"],fixed,policy,pipe,out)}
                if cuts["pose"] == cuts["visual"]:
                    arms["visual"] = dict(arms["pose"], reuse="pose",condition="visual")
                else:
                    arms["visual"] = branch(case,"visual",cuts["visual"],fixed,policy,pipe,out)
                payload = dict(case=case,arms=arms,cuts=cuts,matched_replay=fixed,reference_probe_cuts=other_cuts,
                               lock=filehash(LOCK),control_lock=filehash(CONTROL_LOCK))
                write_row(out/"results.jsonl",payload)
                print("DONE",case,{a:row["success"] for a,row in arms.items()},cuts,flush=True)
        assert fp(policy.runtime.model) == plan["point"]["fingerprint"]
    write(out/"complete.json", dict(job=allocated["JobId"], cases=selection, slot=slot, protected_cases_read=0,
                                   lock=filehash(LOCK),control_lock=filehash(CONTROL_LOCK),
                                   reused=sorted(set(selection)&set(reusing))))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("slot",choices=("pilot","0","1","2","3"))
    cli.add_argument("--reference",nargs="*",type=Path,default=[])
    cli.add_argument("--prior",nargs="*",type=Path,default=[])
    args=cli.parse_args()
    evaluate(args.slot,args.reference,args.prior)
