"""Test an explicit remaining-goal instruction at the exact same observed handoff."""
from argparse import ArgumentParser
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np

import continue_native as native
from restart_registry import SOURCE_ARCHIVE

HERE = native.HERE
LOCK = HERE/"remaining_goal_retry_lock.json"
ORIGINAL_LOCK = HERE/"remaining_goal_lock.json"
BASE_PLAN = HERE/"continuation_smoke_retry_lock.json"
BASE_RESULT = HERE/"continuation_smoke_verified.json"
BASE_JOB = HERE/"continue_GPU_7733778"


def freeze():
    config = native.read(ORIGINAL_LOCK)
    assert not LOCK.exists()
    assert all(native.filehash(Path(path)) == hashval for path,hashval in config["sources"].items())
    paths = (ORIGINAL_LOCK, Path(__file__).resolve(), HERE/"remaining_goal_retry.sbatch", HERE/"remaining-7733991.log")
    config["sources"].update({str(path): native.filehash(path) for path in paths})
    config["previous_job"] = 7733991
    config["retry"] = "Require exact archived observation equality before first prediction and use the original EGL node"
    native.write(LOCK, config)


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
    assert native.filehash(SOURCE_ARCHIVE)==config["archive_sha256"]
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
                assert reset["counter"] == reset["reference_cache_entries_after"] == 0
                torch.manual_seed(7)
                random.seed(7)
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
                    if not packets:
                        assert step==anchor and obs==base["handoff_observation_sha256"], (
                            "pre-action observation mismatch", cid, obs, base["handoff_observation_sha256"]
                        )
                    action = policy.runtime.predict_action(current,seed)
                    assert action.shape==(8,7) and np.isfinite(action).all()
                    assert torch.equal(rng0,torch.get_rng_state()) and torch.equal(rng1,torch.cuda.get_rng_state())
                    packets.append(dict(step=step,seed=seed,obs_hashes=obs,sha256=native.digest(action.tobytes())))
                    pipe.send(("packet",action))
                for field in ("handoff_observation_sha256","handoff_physics_sha256","handoff_goals","handoff_prefix_sha256"):
                    assert result[field]==base[field], (field, result[field], base[field])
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
