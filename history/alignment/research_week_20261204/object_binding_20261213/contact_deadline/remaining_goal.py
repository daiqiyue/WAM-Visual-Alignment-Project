"""Test an explicit remaining-goal instruction at the exact same observed handoff."""
from argparse import ArgumentParser
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import continue_native as native
from restart_registry import SOURCE_ARCHIVE

HERE = native.HERE
LOCK = HERE/"remaining_goal_lock.json"
BASE_PLAN = HERE/"continuation_smoke_retry_lock.json"
BASE_RESULT = HERE/"continuation_smoke_verified.json"
BASE_JOB = HERE/"continue_GPU_7733778"


def freeze():
    base = native.read(BASE_PLAN)
    smoke = native.read(BASE_RESULT)
    assert smoke["plan_sha256"]==native.filehash(BASE_PLAN)
    assert len(base["cases"])==2 and not LOCK.exists()
    cases = base["cases"]
    inputs = [BASE_PLAN,BASE_RESULT,Path(__file__),HERE/"remaining_goal.md",HERE/"remaining_goal.sbatch"]
    clauses = {}
    with ZipFile(SOURCE_ARCHIVE) as outer:
        for cid,spec in cases.items():
            baseline_path = BASE_JOB/f"{cid}-live_immediate.json"
            baseline = native.read(baseline_path)
            assert not baseline["success"] and baseline["terminal_mug"]
            assert baseline["handoff_goals"][0]["satisfied"] and not baseline["handoff_goals"][1]["satisfied"]
            inputs.append(baseline_path)
            with ZipFile(BytesIO(outer.read(spec["item"]["member"]))) as arm:
                archived = json.loads(arm.read("verified.json"))
                instruction = archived["first"]["instruction"]
            first, separator, remaining = instruction.partition(" and put ")
            assert separator and first.startswith("put ") and remaining
            clauses[cid] = "put "+remaining
            spec["alternate_instruction"] = clauses[cid]
    assert len(set(clauses.values()))==1
    sources = dict(base["sources"])
    sources.update({str(p):native.filehash(p) for p in inputs})
    native.write(LOCK,dict(checkpoint=base["checkpoint"],point=base["point"],
                           training_plan=base["training_plan"],cases=cases,sources=sources,
                           predicate_scope="oracle-selected second clause on two exposed cases",
                           archive_sha256=base["archive_sha256"],instructions=clauses,training_updates=0))
    print("Locked prompt-only diagnostic",clauses,flush=True)


def renderer(pipe,tmp,cases):
    prompt, = {record["alternate_instruction"] for record in cases.values()}
    original_packet = native.seeded_packet

    def instructed(_pipe,obs,instruction,step,anchor,shadow):
        assert _pipe is pipe and not shadow
        assert instruction.partition(" and put ")[2] and prompt!=instruction
        return original_packet(pipe,obs,prompt,step,anchor,shadow)

    with patch.object(native,"seeded_packet",instructed):
        native.render(pipe,tmp,cases)


def run():
    import torch
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    job = live_allocation()["JobId"]
    config = native.read(LOCK)
    assert all(native.filehash(Path(p))==h for p,h in config["sources"].items())
    out = HERE/f"remaining_GPU_{job}"
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    results = []
    with torch.no_grad(), TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR","/tmp")) as folder:
        tmp = Path(folder)
        policy,fp = native.restore_runtime(config,tmp/"runtime")
        with patch.object(native,"render",renderer),native.worker(config["cases"],tmp) as pipe:
            for cid,spec in config["cases"].items():
                print("READY",cid,spec["alternate_instruction"],flush=True)
                base = native.read(BASE_JOB/f"{cid}-live_immediate.json")
                anchor = base["anchor"]
                elapsed = time.monotonic()
                reset = policy.reset()
                packets = []
                pipe.send(("trial",cid,"remaining_goal","live_goal"))
                while True:
                    assert pipe.poll(360)
                    message = pipe.recv()
                    if message[0]=="error":
                        raise RuntimeError(message[1])
                    if message[0]=="result":
                        _,result,actions = message
                        break
                    kind,step,seed,obs,current,shadow = message
                    assert kind=="predict" and not shadow and seed==7+(step-anchor)//8
                    assert current.instruction==spec["alternate_instruction"]
                    rng0,rng1 = torch.get_rng_state(),torch.cuda.get_rng_state()
                    action = policy.runtime.predict_action(current,seed)
                    assert action.shape==(8,7) and np.isfinite(action).all()
                    assert torch.equal(rng0,torch.get_rng_state()) and torch.equal(rng1,torch.cuda.get_rng_state())
                    packets.append(dict(step=step,seed=seed,obs_hashes=obs,sha256=native.digest(action.tobytes())))
                    pipe.send(("packet",action))
                for field in ("handoff_observation_sha256","handoff_physics_sha256","handoff_goals","handoff_prefix_sha256"):
                    assert result[field]==base[field]
                assert result["first_packet_sha256"]==packets[0]["sha256"]
                assert result["executed_sha256"]==native.command_digest(actions)
                result.update(new_instruction=spec["alternate_instruction"],baseline_success=base["success"],
                              baseline_terminal_other=base["terminal_other"],seconds=time.monotonic()-elapsed,
                              reset=reset,packets=packets)
                native.write(out/f"{cid}.json",result)
                np.save(out/f"{cid}.npy",actions)
                results.append(result)
                print("DONE",cid,result["success"],result["terminal_goals"],flush=True)
        assert fp(policy.runtime.model)==config["point"]["fingerprint"]
    native.write(out/"verified.json",dict(job=job,lock=native.filehash(LOCK),results=results,
                 executed=2,protected_cases_read=0,training_updates=0))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    if p.parse_args().freeze:
        freeze()
    else:
        run()
