"""Render the locked development tapes and execute matched learned continuations."""
from argparse import ArgumentParser
from contextlib import contextmanager
import multiprocessing as mp
import os
from pathlib import Path
import random
import time
import traceback
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from anchor_replay import initial
from continue_native import filehash, restore_runtime, write
from gate import ARMS, FIRST, HERE, MAX_STEPS, SECOND, STRIDE, FrozenGate, ReleaseWindow, pick_switch
from restart_registry import SOURCE_ARCHIVE, command_digest, digest, read, reconstruct, source_tape

LOCK = HERE / "locked.json"
RESULTS = HERE / "runs"


def rgb_hash(obs):
    return [digest(a.tobytes()) for a in obs]


def take_measurement(trace, first, second, mug):
    _, contacts, xyz, truth = trace.samples[-1]
    reached = truth[first]
    detached = reached and not contacts[mug]
    stable = len(trace.samples) >= STRIDE and all(
        row[3][first] and not row[1][mug] for row in trace.samples[-STRIDE:])
    return dict(attained=reached, detached=detached, stable=stable, other=truth[second], subject=xyz[mug])


def measured_trial(pipe, factory, spec, tape, state, run_id, branch, cut, expected):
    from expanded_plus.environment import current_observation, initialized
    from v149_background_contact_replay.replay import Trace
    from wrappers.models import CurrentObservation

    case = spec["item"]["case"]
    task = spec["role_task"]
    starts = ReleaseWindow()
    commands = []
    samples = []
    actual_cut = None
    actual_cut_hashes = None
    packet = ()  # Filled before retrieving the first expert action.
    reason = "step_limit"
    with initialized(factory, case, 10) as (env, obs):
        np.testing.assert_array_equal(env.get_sim_state(), state)
        assert not env.check_success()
        instruction = env.language_instruction
        trace = Trace(env)
        first = trace.goals.index(list(FIRST))
        second = trace.goals.index(list(SECOND[task]))
        mug = trace.names.index(trace.subject_bodies[FIRST[1]])
        cup_state = env.env.object_states_dict[FIRST[1]]
        receiver_state = env.env.object_states_dict[FIRST[2]]
        trace.record(env, None)
        switch = len(tape) if cut is None else cut
        assert cut is None or (0 < cut <= len(tape) and cut % STRIDE == 0)
        for step in range(len(tape) if run_id == "probe" else MAX_STEPS):
            if run_id == "probe" and starts.eligible(step):
                values = current_observation(obs)
                hashes = rgb_hash(values)
                # The scoring process never sends physical annotations into the readouts.
                pipe.send(("observe", values, task, step))
                tag, probs, points, runtime = pipe.recv()
                assert tag == "phase"
                physical = take_measurement(trace, first, second, mug)
                if points:
                    receiver = np.asarray(receiver_state.get_geom_state()["pos"])
                    cup = np.asarray(cup_state.get_geom_state()["pos"])
                    shifted = cup - receiver
                    prediction = np.array(points["relative_location"])[0, 0]
                    physical["receiver"] = receiver.tolist()
                    physical["relative_xy_error_cm"] = float(100 * np.linalg.norm(prediction[:2] - shifted[:2]))
                samples.append(dict(step=step, open_age=starts.opened, obs=hashes, probs=probs,
                                    readout_seconds=runtime, measured=physical))
            if run_id != "probe" and step >= switch:
                if actual_cut is None or (step - switch) % STRIDE == 0:
                    images = current_observation(obs)
                    hashes = rgb_hash(images)
                    if actual_cut is None:
                        actual_cut = step
                        actual_cut_hashes = hashes
                        if expected is not None:
                            assert hashes[2] == expected[2], (case["case_id"], step)
                    pipe.send(("act", step, 7 + step // STRIDE,
                               CurrentObservation(*images, instruction), hashes))
                    tag, packet = pipe.recv()
                    assert tag == "packet" and packet.shape == (STRIDE, 7) and np.isfinite(packet).all()
                action = packet[(step-switch) % STRIDE].copy()
                action[6] = 1 if action[6] < 0.5 else -1
            else:
                action = tape[step]
            commands.append(action.copy())
            obs, _, done, _ = env.step(action.tolist())
            starts.advance(action[6])
            trace.record(env, bool(action[6] > 0))
            if done or env.check_success():
                reason = "goal" if env.check_success() else "simulator_done"
                break
        actual = np.array(commands)
        upto = len(actual) if actual_cut is None else actual_cut
        np.testing.assert_array_equal(actual[:upto], tape[:upto])
        if run_id == "probe":
            # Only physical action tapes previously accepted by the fixed replay are used.
            ref = spec["registry"]["anchors"][branch]
            assert len(actual) == ref["observed_source_end"], (case["case_id"], branch, len(actual), ref)
            assert command_digest(actual) == ref["full_tape_sha256"]
            assert bool(env.check_success()) == ref["terminal_success"]
        return dict(case=case["case_id"], scope=case["category"], task=task, branch=branch,
                    condition=run_id, cut=cut, execution_cut=actual_cut, steps=len(actual),
                    success=bool(env.check_success()), reason=reason, actual_intervention_observation=actual_cut_hashes,
                    recorded_cut_observation=expected, measured_terminal=take_measurement(trace, first, second, mug),
                    sha256_executed=command_digest(actual), samples=samples), actual


def renderer(pipe, folder, cases):
    from expanded_plus.environment import bind_renderer

    try:
        _, factory = bind_renderer(folder / "egl")
        with ZipFile(SOURCE_ARCHIVE) as archive:
            raw = {key:(initial(archive, spec["item"]), source_tape(archive, spec["item"]))
                   for key, spec in cases.items()}
        pipe.send(("ready", None))
        while True:
            request = pipe.recv()
            if request[0] == "stop":
                return
            case, condition, branch, cut, expected = request
            spec = cases[case]
            start, original = raw[case]
            if branch == "original":
                tape = original
            else:
                registered, = [r for r in read(HERE.parent/"contact_deadline"/spec["registry"]["witness_source"])["rows"]
                               if r["case"] == case]
                tape = reconstruct(original, registered["arms"][branch])
            score, actual = measured_trial(pipe, factory, spec, tape, start, condition, branch, cut, expected)
            pipe.send(("result", score, actual))
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


@contextmanager
def spawn_worker(folder, cases):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    p = ctx.Process(target=renderer, args=(child, folder, cases))
    p.start()
    child.close()
    try:
        assert parent.poll(300), "renderer not ready in 300 seconds"
        message = parent.recv()
        if message[0] != "ready":
            raise RuntimeError(message)
        yield parent
    finally:
        if p.is_alive():
            try:
                parent.send(("stop",))
            except OSError:
                pass
        parent.close()
        p.join(15)
        if p.is_alive():
            p.terminate()
            p.join(15)


def matched_parity(gate, points):
    deviations = {arm: [] for arm in ARMS}
    for row in points:
        with np.load(row["images"], allow_pickle=False) as source:
            i, = np.where(source[f"e{row['episode']}_frames"] == row["frame"])[0]
            image, wrist = source[f"e{row['episode']}_images"][i]
        comparison, _ = gate.score(image, wrist, np.array(row["pose"]), row["task"], row["frame"])
        for key in ARMS:
            delta = np.abs(np.array(comparison[key][0]) - row["probs"][key])
            deviations[key].append(delta.tolist())
    maximum = {key: float(np.max(value)) for key, value in deviations.items()}
    assert maximum["pose"] < 0.00001, maximum
    assert max(maximum.values()) < 0.03, maximum
    return maximum


def run_request(pipe, request, gate=None, policy=None):
    import torch

    requests = []
    pipe.send(request)
    while True:
        assert pipe.poll(360), f"renderer stopped progressing on {request[:4]}"
        message = pipe.recv()
        if message[0] == "error":
            raise RuntimeError(message[1])
        if message[0] == "observe":
            assert gate is not None and policy is None
            _, values, task, step = message
            t = time.monotonic()
            out, geom = gate.score(*values, task, step)
            pipe.send(("phase", out, geom, time.monotonic()-t))
        elif message[0] == "act":
            assert policy is not None and gate is None
            _, step, seed, current, hashes = message
            assert seed == 7 + step // STRIDE
            if requests:
                assert step - requests[-1]["step"] == STRIDE
            before = torch.get_rng_state()
            before_cuda = torch.cuda.get_rng_state()
            output = policy.runtime.predict_action(current, seed)
            assert torch.equal(before, torch.get_rng_state()) and torch.equal(before_cuda, torch.cuda.get_rng_state())
            requests.append(dict(step=step,seed=seed,obs=hashes,packet_sha256=digest(output.tobytes())))
            pipe.send(("packet", output))
        elif message[0] == "result":
            result, actions = message[1:]
            assert len(actions) == result["steps"] and command_digest(actions) == result["sha256_executed"]
            return dict(result, packets=requests), actions
        else:
            raise ValueError(message[0])


def write_row(out, record):
    import json

    with out.open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run(mode, slot, probe_paths, prior_paths):
    import torch
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    allocated = live_allocation()
    plan = read(LOCK)
    assert plan["protected_cases_read"] == 0
    assert all(filehash(path) == v for path, v in plan["sources"].items())
    assert filehash(SOURCE_ARCHIVE) == plan["archive_sha256"]
    cases = plan["pilot"] if slot == "pilot" else plan["case_groups"][int(slot)]
    selection = {key: plan["cases"][key] for key in cases}
    out = RESULTS / f"{mode}_{allocated['JobId']}"
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    reused = loaded_rows(probe_paths, mode="probe") if mode == "probe" else {}
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR", "/tmp")) as temp:
        tmp = Path(temp)
        if mode == "probe":
            gate = FrozenGate(plan)
            parity = matched_parity(gate, plan["parity"])
            write(out / "feature_parity.json", parity)
            with spawn_worker(tmp, selection) as pipe:
                for key in cases:
                    if key in reused:
                        continue
                    rows = {}
                    for branch in ("original", "live_goal"):
                        print("RENDER", key, branch, flush=True)
                        measured, _ = run_request(pipe, (key, "probe", branch, None, None), gate=gate)
                        rows[branch] = measured
                    write_row(out/"results.jsonl", dict(case=key, branches=rows, lock=filehash(LOCK)))
                    print("DONE", key, {k:len(v["samples"]) for k,v in rows.items()}, flush=True)
        else:
            policy, fingerprint = restore_runtime(plan, tmp/"runtime")
            prior = loaded_rows(probe_paths, mode="probe")
            reused = loaded_rows(prior_paths, mode="continue")
            with spawn_worker(tmp, selection) as pipe:
                for key in cases:
                    if key in reused:
                        continue
                    fixed = prior[key]["branches"]["original"]
                    samples = fixed["samples"]
                    cuts = {arm:pick_switch(samples, arm, plan["thresholds"][arm]["threshold"])
                            for arm in ("pose", "visual")}
                    indexed = {point["step"]:point for point in samples}
                    arms = {}
                    for arm, cut in cuts.items():
                        if arm == "visual" and cut == cuts["pose"]:
                            arms[arm] = dict(arms["pose"], reuse="pose", condition=arm)
                            continue
                        if cut is None and (fixed["success"] or fixed["steps"]==MAX_STEPS):
                            arms[arm] = dict(fixed, reuse="archive", condition=arm, samples=[])
                            continue
                        reset = policy.reset()
                        assert reset["counter"]==reset["reference_cache_entries_after"]==0
                        random.seed(7)
                        expected = indexed[cut]["obs"] if cut is not None else None
                        print("CONTINUE", key, arm, cut, flush=True)
                        score, actions = run_request(pipe, (key, arm, "original", cut, expected), policy=policy)
                        np.save(out/f"{key}-{arm}.npy",actions)
                        arms[arm] = dict(score, reset=reset, trigger_point=indexed.get(cut))
                    write_row(out/"results.jsonl", dict(case=key, arms=arms, cuts=cuts, lock=filehash(LOCK)))
                    print("DONE", key, {a:v["success"] for a,v in arms.items()},cuts, flush=True)
            assert fingerprint(policy.runtime.model) == plan["point"]["fingerprint"]
    write(out/"complete.json", dict(job=allocated["JobId"], mode=mode, slot=slot, intended=cases, lock=filehash(LOCK),
                                   reused=sorted(set(cases)&set(reused)), protected_cases_read=0,
                                   input_probes=[str(p) for p in probe_paths] if mode=="continue" else []))


def loaded_rows(paths, mode):
    import json

    rows = {}
    sha = filehash(LOCK)
    body = "branches" if mode == "probe" else "arms"
    for path in paths:
        for line in (path/"results.jsonl").read_text().splitlines():
            row = json.loads(line)
            assert body in row and row["lock"] == sha
            assert row["case"] not in rows
            rows[row["case"]] = row
    return rows


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("probe","continue"))
    p.add_argument("slot",choices=("pilot","0","1","2","3"))
    p.add_argument("--probes",nargs="*",type=Path,default=[])
    p.add_argument("--prior",nargs="*",type=Path,default=[])
    a = p.parse_args()
    run(a.mode,a.slot,a.probes,a.prior)
