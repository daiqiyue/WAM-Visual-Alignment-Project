"""Verify all observed development handoffs before broader frozen-policy re-evaluation."""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback
from zipfile import ZipFile

from anchor_replay import exact_restart, initial
from restart_registry import ARMS, HERE, SOURCE_ARCHIVE, read, source_tape

SHARDS = 8


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else digest_stream(stream)


def digest_stream(stream):
    h = hashlib.sha256()
    for block in iter(lambda:stream.read(1024**2),b""):
        h.update(block)
    return h.hexdigest()


def write(path,result):
    with Path(path).open("x") as out:
        json.dump(result,out,indent=2,allow_nan=False)


def freeze(out):
    roster = read(HERE/"restart_registry.json")
    old = read(HERE/"anchor-7733457.json")
    physics = read(HERE/"verified.json")
    assert roster["source_score_sha256"] == sha(HERE/"verified.json") and physics["verified_all"]
    items = {r["case"]:r for r in roster["cases"] if r["category"]!="Language Instructions"}
    assert len(items)==56
    eligible = {cid for cid,r in items.items() if all(
        a["restart_commands"] is not None for a in r["anchors"].values())}
    reuse = {case["case"]:case for case in old["cases"]}
    assert len(eligible)==50 and len(reuse)==2 and reuse.keys()<=eligible
    fresh = sorted(eligible-set(reuse))
    groups = [fresh[i::SHARDS] for i in range(SHARDS)]
    assert all(len(group)==6 for group in groups)
    paths = [Path(__file__),HERE/"anchor_panel.md",HERE/"anchor_panel.sbatch",HERE/"restart_registry.py",
             HERE/"anchor_replay.py",HERE/"lock.json",HERE/"verified.json",HERE/"restart_registry.json",
             HERE/"anchor-7733457.json",*(HERE/s["archive"] for s in physics["segments"])]
    write(out,dict(registered=items,reused_witnesses=reuse,
                   unobserved=sorted(set(items)-eligible),groups=groups,
                   sources={str(p):sha(p) for p in paths},observed=len(eligible),
                   outside_scope="language-only and reserved panels",new_policy_rollouts=0))
    print("LOCKED",len(items),"observed",len(eligible),"reused",len(reuse),"fresh",len(fresh),flush=True)


def run(plan,slot,out):
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging
    import torch

    assert not torch.cuda.is_available() and os.environ["MUJOCO_GL"]=="disable"
    spec = read(plan)
    assert all(sha(Path(p))==h for p,h in spec["sources"].items())
    initial_manifest = read(HERE/"lock.json")
    assert sha(SOURCE_ARCHIVE)==initial_manifest["archive_sha256"]
    os.environ["LIBERO_CONFIG_PATH"] = str(CONFIG)
    sys.path.insert(0,str(VENDOR))
    torch.set_num_threads(1)
    cases = {r["case"]["case_id"]:r for group in initial_manifest["cases"] for r in group}
    records = []
    failed = []
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR","/tmp")) as folder, ZipFile(SOURCE_ARCHIVE) as archive:
        prepare_simulator_logging(Path(folder)/"sim")
        from libero.libero.envs import env_wrapper

        for cid in spec["groups"][slot]:
            print("BEGIN",cid,flush=True)
            row = spec["registered"][cid]
            item = cases[cid]
            prior, = [r for r in read(HERE/row["witness_source"])["rows"] if r["case"]==cid]
            try:
                source = source_tape(archive,item)
                checkpoint = initial(archive,item)
                answers = {name:exact_restart(env_wrapper.ControlEnv,item["case"],checkpoint,
                                               source,prior["arms"][name],row["anchors"][name])
                           for name in ARMS}
                records.append(dict(case=cid,raw_start=row["raw_start"],arms=answers))
                print("VERIFIED",cid,[v["restart_commands"] for v in answers.values()],flush=True)
            except Exception:
                failed.append(dict(case=cid,trace=traceback.format_exc()))
                print("FAULT",cid,failed[-1]["trace"],flush=True)
    write(out,dict(slot=slot,job=os.environ["SLURM_JOB_ID"],lock=sha(plan),results=records,failures=failed))
    if failed:
        raise SystemExit(1)


def verify(plan,job):
    spec = read(plan)
    collected = dict(spec["reused_witnesses"])
    failures = {}
    evidence = []
    for slot,expected in enumerate(spec["groups"]):
        path = HERE/f"anchor_panel_{job}_{slot}.json"
        r = read(path)
        assert r["lock"]==sha(plan) and r["slot"]==slot
        found = {d["case"]:d for d in r["results"]}
        failed = {d["case"]:d for d in r["failures"]}
        assert set(found).isdisjoint(failed) and set(found)|set(failed)==set(expected)
        assert not (set(collected)&set(found))
        for cid,item in found.items():
            refs = spec["registered"][cid]["anchors"]
            assert tuple(item["arms"])==ARMS
            assert item["raw_start"]==spec["registered"][cid]["raw_start"]
            for arm,value in item["arms"].items():
                assert value["restart_prefix_sha256"]==refs[arm]["restart_prefix_sha256"]
                assert value["stable_detached"]==refs[arm]["first_placement_verified"]
        collected.update(found)
        failures.update(failed)
        evidence.append(dict(path=path.name,sha256=sha(path)))
    assert len(collected)+len(failures)+len(spec["unobserved"])==len(spec["registered"])
    write(HERE/"anchor_panel_verified.json",dict(witnesses=collected,untouched=spec["unobserved"],
          failures=failures,scope_cases=len(spec["registered"]),verified=len(collected),evidence=evidence,
          new_policy_rollouts=0,protected_cases_read=0,complete=not failures))
    print("VERIFIED",len(collected),"UNTUCHED",len(spec["unobserved"]),"ERROR",len(failures))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--freeze",type=Path)
    parser.add_argument("--plan",type=Path)
    parser.add_argument("--slot",type=int)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--verify",type=int)
    args=parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    elif args.verify:
        verify(args.plan,args.verify)
    else:
        run(args.plan,args.slot,args.out)
