"""Retry only unscored camera resets, preserving real observations and scored triplets."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import importlib

import numpy as np

from v33.common import digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe

from . import paired_anchored as anchor
from . import paired_coc as base
from .paired_coc_readback import verify


ROOT = base.BASE / "paired_reset_retry"
PLAN = ROOT / "plan.json"
MAX_RESETS = 8
ORIGINAL_TRIAL = base.run_trial
ORIGINAL_RENDER = anchor.render


class RetryBeforeActions(BaseException):
    pass


def renderer(pipe,suite,folder,mode,contract):
    name,entry=("run_diagnostic","rollout") if suite=="clean" else ("evaluate_plus","run")
    module=importlib.import_module(name)
    original=getattr(module,entry)

    def guarded(proxy,spec,destination,**kwargs):
        dest=Path(destination)
        target=dest/"required_first_observation.json"
        if not target.exists():
            return original(proxy,spec,dest,**kwargs)
        expected=base.read(target)
        previous=proxy.action
        attempts=[]
        for _ in range(MAX_RESETS):
            seen=False
            def first(current,seed):
                nonlocal seen
                if not seen:
                    raw=base.read(dest/"raw_initial_state_guard.json")
                    assert raw["passed"] and raw["canonical_float64_sha256"]==expected["raw_initial_sha256"]
                    assert seed==7
                    state=np.load(dest/"initial_sim_state.npy",allow_pickle=False)
                    facts=anchor.inputs(current,state)
                    peer=expected["anchor"]["actual"]
                    stable={k:facts[k]==peer[k] for k in peer if k not in ("image_sha256","wrist_sha256")}
                    attempts.append(dict(fields={k:facts[k]==peer[k] for k in peer},state_and_instruction_exact=all(stable.values()),policy_actions_before=0))
                    write(dest/"reset_attempts.json",dict(attempts=attempts,camera_replacements=0))
                    assert all(stable.values()),(spec,stable)
                    if facts!=peer:
                        raise RetryBeforeActions()
                    seen=True
                return previous(current,seed)
            try:
                with patch.object(proxy,"action",first):
                    return original(proxy,spec,dest,**kwargs)
            except RetryBeforeActions:
                assert not seen and np.load(dest/"actions.npy",allow_pickle=False).size==0
        raise RuntimeError(f"No exact first-frame camera match after {MAX_RESETS} zero-action resets: {spec}")

    with patch.object(module,entry,guarded):
        ORIGINAL_RENDER(pipe,suite,folder,mode,contract)


def repeated_anchor(parent,case,physical,raw_reference):
    observed=[]
    for _ in range(MAX_RESETS):
        with TemporaryDirectory(prefix="anchor_v3_") as temp:
            d=Path(temp)
            parent.send(("trial",case["spec"],temp)); assert parent.poll(180)
            assert parent.recv()==("result",dict(status="zero_policy_action_anchor",steps=0))
            values=np.load(d/"initial_sim_state.npy",allow_pickle=False)
            assert values.shape==physical.shape and np.isfinite(values).all()
            facts=base.read(d/"observation.json")
            assert facts["post_warmup_simulator_state_sha256"]==base.array_hash(values)
            authorized=base.read(d/"raw_initial_state_guard.json")
            assert authorized["passed"] and authorized["canonical_float64_sha256"]==raw_reference["raw_initial_state_sha256"]
            old=base.read(case["canonical_start_reference"])
            assert all(facts[k]==old[k] for k in ("instruction","proprio_sha256"))
            residual=float(np.abs(values-physical).max())
            assert residual<=base.MAX_REFERENCE_STATE_DELTA
            if observed:
                assert all(facts[k]==observed[0][k] for k in ("instruction","proprio_sha256","post_warmup_simulator_state_sha256"))
            observed.append(facts)
            if observed.count(facts)>=2:
                return dict(anchor=dict(actual=facts,numerical_residual=residual,
                            historical_camera_exact={k:facts[k]==old[k] for k in ("image_sha256","wrist_sha256")}),
                            repetitions=2,observations=observed,policy_actions=0,
                            raw_initial_sha256=authorized["canonical_float64_sha256"])
    raise RuntimeError(f"No two identical policy-free anchors for {case['case_id']}")


def action_trial(policy,worker,parent,spec,dest):
    required=policy.common[policy.case["case_id"]]
    write(dest/"required_first_observation.json",required)
    return ORIGINAL_TRIAL(policy,worker,parent,spec,dest)


def freeze():
    old,strict=anchor.checked()
    previous=base.read(anchor.ROOT/"dispatch.json")
    assert previous["plan"]==old["identity_sha256"]
    files=(Path(__file__),ROOT/"EVAL_GPU.sbatch",anchor.PLAN,anchor.ROOT/"dispatch.json")
    payload=dict(old,utc=now(),repeats_before_action_limit=MAX_RESETS,first_camera_pixels_ever_replaced=False,
                 previous_anchored_jobs=previous,previous_anchored_id=old["identity_sha256"],
                 strict_source_pinned=sha(base.PLAN),sources={str(f):sha(f) for f in files})
    del payload["identity_sha256"]
    payload["identity_sha256"]=digest(payload)
    assert not PLAN.exists();write(PLAN,payload)
    print(PLAN,payload["identity_sha256"],flush=True)


def run(shard):
    p=base.read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    old,strict=anchor.checked()
    assert old["identity_sha256"]==p["previous_anchored_id"] and sha(base.PLAN)==p["strict_source_pinned"]
    previous=p["previous_anchored_jobs"]["shards"][str(shard)]["job"]
    terminal=observe(previous)
    assert terminal[0] in ("COMPLETED","FAILED","TIMEOUT","NODE_FAIL","OUT_OF_MEMORY")
    folder=anchor.ROOT/f"GPU_{previous}"
    name="completed.json" if terminal[0]=="COMPLETED" else "progress.json"
    # The existing scorer reuses all full triples, whichever exact-camera protocol produced them.
    first,_=anchor.archived_triplets(shard,old,strict)
    group={}
    if (folder/name).exists():
        r=base.read(folder/name)
        assert r["job"]==previous and r["plan"]==old["identity_sha256"]
        for v in r["rows"]:
            arms=group.setdefault(v["case"],{})
            assert v["arm"] not in arms
            arms[v["arm"]]=v
    kept=first.copy()
    once={row["case"] for row in first}
    for cid,arms in group.items():
        if cid in once or set(arms)!=set(base.ARMS):
            continue
        assert all(v["state"]==arms["native"]["state"] for v in arms.values())
        for row in arms.values():
            verify(row,old)
            kept.append(dict(row,previous_rollout_job=previous))
    assert len({(r["case"],r["arm"]) for r in kept})==len(kept)

    with (patch.multiple(anchor,ROOT=ROOT,checked=lambda:(p,strict),archived_triplets=lambda *args:(kept,previous),
                        render=renderer,anchor=repeated_anchor),patch.object(base,"run_trial",action_trial)):
        anchor.score(shard)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--freeze",action="store_true")
    choice.add_argument("--shard",type=int,choices=range(7))
    args=parser.parse_args()
    freeze() if args.freeze else run(args.shard)
