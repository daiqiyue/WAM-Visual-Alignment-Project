"""Replay exact observed handoffs and test a frozen native continuation."""
from argparse import ArgumentParser
from contextlib import contextmanager
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import time
import traceback
from zipfile import ZipFile

import numpy as np

from anchor_replay import initial
from restart_registry import HERE, SOURCE_ARCHIVE, command_digest, digest, read, reconstruct, source_tape

ROOT = HERE.parents[3]
POINT = ROOT/"alignment/v320_contact_lead_visual_probe/plan.json"
EXPECTED_CHECKPOINT = "1d4a727eba26d809e1098be1799ce0c23b5f842b1c7fbd34d4885d95fc4f7a79"
ORIGINS = (
    ("live_delayed","live_goal"),
    ("live_immediate","live_goal"),
    ("prior_immediate","clean_goal"),
    ("original_immediate","original"),
)
TARGET = ["on","porcelain_mug_1","plate_1"]
MAX_STEPS = 520
REPLAN = 8


def write(path,value):
    import json

    with Path(path).open("x") as out:
        json.dump(value,out,indent=2,allow_nan=False)


def filehash(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def freeze(out):
    cohort = read(HERE/"lock.json")
    verified = read(HERE/"verified.json")
    anchor = read(HERE/"anchor-7733457.json")
    registry = read(HERE/"restart_registry.json")
    point_data = read(POINT)
    assert verified["verified_all"] and anchor["new_policy_rollouts"] == 0
    assert registry["source_score_sha256"] == filehash(HERE/"verified.json")
    assert point_data["only_original_clean"] and point_data["point"]["step"] == 10000
    receipt = point_data["point"]["receipt"]
    assert filehash(receipt["path"]) == receipt["sha256"] == EXPECTED_CHECKPOINT
    assert filehash(SOURCE_ARCHIVE) == cohort["archive_sha256"]
    evidence = {r["case"]:r for r in registry["cases"]}
    inputs = [Path(__file__),HERE/"continuation_smoke.md",HERE/"continue_gpu.sbatch",
              HERE/"lock.json",HERE/"verified.json",HERE/"restart_registry.json",HERE/"anchor-7733457.json",
              POINT,Path(point_data["checkpoint_plan"]),ROOT/"alignment/expanded_plus/environment.py",
              ROOT/"alignment/v6/runtime.py",ROOT/"alignment/v124_future_noise_medoid/screen.py"]
    selected = {}
    for witness in anchor["cases"]:
        cid = witness["case"]
        row = evidence[cid]
        assert row["raw_start"] == witness["raw_start"]
        for branch,result in witness["arms"].items():
            ref = row["anchors"][branch]
            assert result["restart_prefix_sha256"] == ref["restart_prefix_sha256"]
            assert result["restart_commands"] == ref["restart_commands"] <= 520
        actual, = [r for shard in cohort["cases"] for r in shard if r["case"]["case_id"] == cid]
        assert actual["case"]["expected_noise_code"] == 0
        assert row["anchors"]["live_goal"]["observed_source_end"] == MAX_STEPS
        witness_path = HERE/row["witness_source"]
        assert any(q["archive"] == witness_path.name and filehash(witness_path) == q["sha256"] for q in verified["segments"])
        inputs.append(witness_path)
        selected[cid] = dict(item=actual,witness=witness["arms"],registry=row)
    assert len(selected) == 2 and len({r["registry"]["raw_start"] for r in selected.values()}) == 2
    write(out,dict(sources={str(p):filehash(p) for p in inputs},checkpoint=receipt,point=point_data["point"],
                   training_plan=point_data["checkpoint_plan"],archive_sha256=cohort["archive_sha256"],
                   cases=selected,conditions=[list(pair) for pair in ORIGINS],max_steps=MAX_STEPS,
                   scope="two exposed handoff integration fixtures, not representative",
                   inaccessible_panel_opened=False,training_updates=0))


def seeded_packet(pipe,obs,instruction,step,anchor,shadow):
    from expanded_plus.environment import current_observation
    from wrappers.models import CurrentObservation

    values = current_observation(obs)
    assert all(im.max() > im.min() for im in values[:2])
    hashes = [digest(x.tobytes()) for x in values]
    slot = (step-anchor)//REPLAN
    pipe.send(("predict",step,7+slot,hashes,CurrentObservation(*values,instruction),shadow))
    label,packet = pipe.recv()
    assert label=="packet"
    assert packet.shape==(8,7) and np.isfinite(packet).all()
    return packet,hashes


def trial(pipe,factory,spec,case_data,condition,branch):
    from expanded_plus.environment import initialized
    from v149_background_contact_replay.replay import Trace

    case = spec["item"]["case"]
    initial_state,source = case_data
    witness = spec["witness"][branch]
    registry = spec["registry"]["anchors"][branch]
    dated, = [r for r in read(HERE/spec["registry"]["witness_source"])["rows"] if r["case"]==case["case_id"]]
    physical = reconstruct(source,dated["arms"][branch])
    anchor = registry["restart_commands"]
    reference = physical[:anchor]
    assert command_digest(reference)==witness["restart_prefix_sha256"]
    executed = []
    with initialized(factory,case,10) as (env,obs):
        np.testing.assert_array_equal(env.get_sim_state(),initial_state)
        assert not env.check_success()
        instruction = env.language_instruction
        trace = Trace(env)
        assert len(trace.goals)==2 and TARGET in trace.goals
        target_index = trace.goals.index(TARGET)
        mug = trace.names.index(trace.subject_bodies[TARGET[1]])
        trace.record(env,None)

        def step(action):
            nonlocal obs
            obs,_,done,_ = env.step(action.tolist())
            executed.append(action.copy())
            trace.record(env,bool(action[6]>0))
            return done or env.check_success()

        for action in reference:
            assert not step(action), "terminal state before the verified handoff"
        assert command_digest(env.get_sim_state())==witness["restart_simulator_state_sha256"]
        measured = [dict(predicate=g,satisfied=truth) for g,truth in zip(trace.goals,trace.samples[-1][3],strict=True)]
        assert measured==witness["goals"]
        arrived = all(s[1][mug]==0 and s[3][target_index] for s in trace.samples[anchor-7:anchor+1])
        assert arrived==witness["stable_detached"]

        delayed = condition=="live_delayed"
        first,first_obs = seeded_packet(pipe,obs,instruction,anchor,anchor,delayed)
        continuation = list(physical[anchor:]) if delayed else []
        reason = "520_step_limit"
        cut = None
        while len(executed)<MAX_STEPS:
            t = len(executed)
            if delayed and continuation:
                action = continuation.pop(0)
            else:
                slot = (t-anchor)%REPLAN
                if t==anchor:
                    packet = first
                elif cut is None or slot==0:
                    packet,_ = seeded_packet(pipe,obs,instruction,t,anchor,False)
                if cut is None:
                    cut = t
                action = packet[slot].copy()
                action[6] = 1 if action[6]<.5 else -1
            if step(action):
                reason = "simulator_success" if env.check_success() else "simulator_done"
                break
        actual = np.asarray(executed)
        np.testing.assert_array_equal(actual[:anchor],reference)
        differing = np.flatnonzero(np.any(actual[:len(physical)]!=physical[:len(actual)],axis=1))
        first_change = int(differing[0]) if len(differing) else (len(physical) if len(actual)>len(physical) else None)
        if delayed and len(physical)==MAX_STEPS:
            np.testing.assert_array_equal(actual,physical)
            assert bool(env.check_success())==registry["terminal_success"]
        result = dict(case=case["case_id"],condition=condition,branch=branch,anchor=anchor,
                      handoff_observation_sha256=first_obs,handoff_physics_sha256=witness["restart_simulator_state_sha256"],
                      handoff_prefix_sha256=command_digest(actual[:anchor]),handoff_goals=measured,
                      shadow_only=delayed,first_packet_sha256=digest(first.tobytes()),steps=len(actual),
                      first_native_executed_at=cut,first_change_from_branch_tape=first_change,
                      success=bool(env.check_success()),reason=reason,
                      terminal_goals=[dict(predicate=g,satisfied=truth)
                                      for g,truth in zip(trace.goals,trace.samples[-1][3],strict=True)],
                      terminal_mug=trace.samples[-1][3][target_index],
                      terminal_other=trace.samples[-1][3][1-target_index],
                      detached_mug_last_8=all(s[1][mug]==0 and s[3][target_index] for s in trace.samples[-8:]),
                      executed_sha256=command_digest(actual))
        return result,actual


def render(pipe,tmp,cases):
    from expanded_plus.environment import bind_renderer

    try:
        _,factory = bind_renderer(tmp/"egl")
        with ZipFile(SOURCE_ARCHIVE) as archive:
            tapes = {cid:(initial(archive,v["item"]),source_tape(archive,v["item"])) for cid,v in cases.items()}
        pipe.send(("ready",None))
        while True:
            msg = pipe.recv()
            if msg[0]=="stop":
                return
            _,cid,condition,branch = msg
            result,actions = trial(pipe,factory,cases[cid],tapes[cid],condition,branch)
            pipe.send(("result",result,actions))
    except Exception:
        pipe.send(("error",traceback.format_exc()))
    finally:
        pipe.close()


def restore_runtime(config,out):
    from v124_future_noise_medoid import screen
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
    from v92_checkpoint_io.checkpoint import load
    from v3.evaluate import Policy

    runtime = screen.restore(out,screen.checked())
    checkpoint = config["point"]
    assert load(checkpoint["receipt"],runtime,read(Path(config["training_plan"])))["step"] == 10000
    fingerprint = FrozenCheckpointFingerprint()
    assert fingerprint(runtime.model) == checkpoint["fingerprint"]
    assert runtime.teacher is None
    runtime.model.eval().requires_grad_(False)
    return Policy(runtime),fingerprint


@contextmanager
def worker(cases,tmp):
    context = mp.get_context("spawn")
    parent,child = context.Pipe()
    process = context.Process(target=render,args=(child,tmp,cases))
    process.start()
    child.close()
    try:
        assert parent.poll(300),"initial rendering process startup timeout"
        status,body = parent.recv()
        if status!="ready":
            raise RuntimeError(body)
        yield parent
    finally:
        if process.is_alive():
            try:
                parent.send(("stop",))
            except OSError:
                pass
        parent.close()
        process.join(15)
        if process.is_alive():
            process.terminate()
            process.join(15)


def run(plan):
    import torch
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    allocation = live_allocation()
    config = read(plan)
    assert [tuple(pair) for pair in config["conditions"]]==list(ORIGINS)
    assert all(filehash(Path(p))==sha for p,sha in config["sources"].items())
    assert filehash(SOURCE_ARCHIVE)==config["archive_sha256"]
    out = HERE/f"continue_GPU_{allocation['JobId']}"
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    results = []
    with torch.no_grad(), TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR","/tmp")) as folder:
        tmp = Path(folder)
        policy,fp = restore_runtime(config,tmp/"runtime")
        with worker(config["cases"],tmp) as pipe:
            for cid,spec in config["cases"].items():
                prefix_pair = {}
                for condition,branch in config["conditions"]:
                    print("READY",cid,condition,flush=True)
                    start = time.monotonic()
                    reset = policy.reset()
                    assert reset["counter"]==reset["reference_cache_entries_after"]==0
                    torch.manual_seed(7)
                    random.seed(7)
                    anchor = spec["registry"]["anchors"][branch]["restart_commands"]
                    packets = []
                    pipe.send(("trial",cid,condition,branch))
                    while True:
                        assert pipe.poll(360),f"continuation action transport timed out on {cid}/{condition}"
                        message = pipe.recv()
                        if message[0]=="error":
                            raise RuntimeError(message[1])
                        if message[0]=="result":
                            _,result,actions = message
                            break
                        kind,step,seed,observation,current,shadow = message
                        assert kind=="predict" and seed==7+(step-anchor)//REPLAN
                        assert not packets or step>packets[-1]["step"]
                        assert shadow==(condition=="live_delayed" and step==anchor)
                        rng0 = torch.get_rng_state()
                        rng1 = torch.cuda.get_rng_state()
                        packet = policy.runtime.predict_action(current,seed)
                        assert torch.equal(rng0,torch.get_rng_state()) and torch.equal(rng1,torch.cuda.get_rng_state())
                        assert packet.shape==(8,7) and np.isfinite(packet).all()
                        packets.append(dict(step=step,shadow=shadow,observed_hashes=observation,video_seed=seed,
                                            action_seed=seed+1,action_sha256=digest(packet.tobytes())))
                        pipe.send(("packet",packet))
                    assert len(packets)>0 and result["first_packet_sha256"]==packets[0]["action_sha256"]
                    assert result["executed_sha256"]==command_digest(actions)
                    if condition.startswith("live_"):
                        prefix_pair[condition] = (result["handoff_observation_sha256"],result["first_packet_sha256"])
                    result.update(reset=reset,packets=packets,elapsed=time.monotonic()-start)
                    np.save(out/f"{cid}-{condition}.npy",actions)
                    write(out/f"{cid}-{condition}.json",result)
                    results.append(result)
                    print("DONE",cid,condition,result["success"],result["steps"],result["terminal_goals"],flush=True)
                assert prefix_pair["live_delayed"]==prefix_pair["live_immediate"]
        assert fp(policy.runtime.model)==config["point"]["fingerprint"]
    write(out/"verified.json",dict(job=allocation["JobId"],plan_sha256=filehash(plan),cases=len(config["cases"]),
                                   score_scope=config["scope"],training_updates=0,protected_cases_read=0,
                                   verified_live_handoff_packet_matches=len(config["cases"]),rows=results))


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--freeze",type=Path)
    parser.add_argument("--plan",type=Path)
    options = parser.parse_args()
    if options.freeze:
        freeze(options.freeze)
    else:
        run(options.plan)
