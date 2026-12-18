"""Evaluate the first native pre-opening packet with three paired interventions."""

from argparse import ArgumentParser
from contextlib import contextmanager
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from anchor_replay import initial
from continue_native import filehash, restore_runtime, write
from gate import ASSETS, FIRST, MAX_STEPS, SECOND, FrozenGate
from packet import ARMS, STRIDE, FirstOpening, action_packet, packet_edits
from receiver_decision import ReceiverReadout
from restart_registry import SOURCE_ARCHIVE, command_digest, digest, read


HERE = Path(__file__).resolve().parent
PLAN = HERE / "locked.json"
COHORT = HERE.parent / "learned_handoff" / "locked.json"
COORDS = ASSETS / "placement_coords_strong_7737272"
MARGIN = ASSETS / "placement_margin_7736915"
SUPPORT = HERE.parent / "pose_matched" / "placement_support_7736846.json"


def execute(pipe, factory, item, state, role_task):
    from expanded_plus.environment import current_observation, initialized
    from v149_background_contact_replay.replay import Trace
    from wrappers.models import CurrentObservation

    case = item["case"]
    commands = []
    gate = FirstOpening()
    selected = None
    reason = "step_limit"
    with initialized(factory, case, 10) as (env, obs):
        np.testing.assert_array_equal(env.get_sim_state(), state)
        assert not env.check_success()
        trace = Trace(env)
        first = trace.goals.index(list(FIRST))
        second = trace.goals.index(list(SECOND[role_task]))
        subject = trace.names.index(trace.subject_bodies[FIRST[1]])
        trace.record(env, None)
        for start in range(0, MAX_STEPS, STRIDE):
            current = CurrentObservation(*current_observation(obs), env.language_instruction)
            pipe.send(("predict", start, current, gate.closing_run, gate.consumed))
            tag, packet, opening = pipe.recv()
            assert tag == "packet" and packet.shape == (STRIDE, 7) and np.isfinite(packet).all()
            assert gate.candidate(packet[:, 6]) == opening
            if opening is not None:
                selected = dict(scheduled=start + opening, executed=None, prepacket_state=command_digest(env.get_sim_state()))
            for idx, control in enumerate(packet):
                if selected is not None and start + idx == selected["scheduled"]:
                    assert control[6] == -1
                    selected["executed"] = start + idx
                obs, _, done, _ = env.step(control.tolist())
                commands.append(control.copy())
                gate.execute(control[6])
                trace.record(env, bool(control[6] > 0))
                if done or env.check_success():
                    reason = "goal" if env.check_success() else "simulator_done"
                    break
            if reason != "step_limit":
                break
        physical = np.asarray([(s[1][subject], s[3][first], s[3][second]) for s in trace.samples], dtype=np.uint8)
        success = bool(env.check_success())
        assert success == bool(physical[-1, 1] and physical[-1, 2])
        opened = None if selected is None else selected["executed"]
        stable = None
        if opened is not None and len(commands) >= opened + 24:
            window = physical[opened + 17:opened + 25]
            stable = bool(np.all(window[:, 0] == 0) and np.all(window[:, 1] == 1))
        action = np.asarray(commands)
        result = dict(case=case["case_id"], success=success, steps=len(action), reason=reason,
                      opening=selected, stable_mug_after_opening=stable,
                      terminal_first=bool(physical[-1, 1]), terminal_second=bool(physical[-1, 2]),
                      terminal_detached_first=bool(physical[-1, 1] and not physical[-1, 0]),
                      action_sha256=command_digest(action), physical_sha256=command_digest(physical))
    pipe.send(("result", result, action, physical))


def renderer(pipe, folder, entry):
    from expanded_plus.environment import bind_renderer
    try:
        _, factory = bind_renderer(folder / "egl")
        with ZipFile(SOURCE_ARCHIVE) as archive:
            state = initial(archive, entry["item"])
        pipe.send(("ready", None))
        while pipe.recv() == "execute":
            execute(pipe, factory, entry["item"], state, entry["role_task"])
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


@contextmanager
def worker(folder, entry):
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=renderer, args=(child, folder, entry))
    process.start()
    child.close()
    try:
        assert parent.poll(180), "Renderer startup stalled"
        tag, detail = parent.recv()
        if tag != "ready":
            raise RuntimeError(detail)
        yield parent
    finally:
        if process.is_alive():
            try:
                parent.send("stop")
            except OSError:
                pass
        parent.close()
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join(10)


def predict(pipe, arm, policy, encoder, readout, role_task, coefficient):
    import torch

    packets = []
    native = []
    sent = []
    event = None
    reset = policy.reset()
    assert reset["counter"] == reset["reference_cache_entries_after"] == 0
    pipe.send("execute")
    while True:
        assert pipe.poll(360), "Renderer stopped sending observations"
        message = pipe.recv()
        tag = message[0]
        if tag == "error":
            raise RuntimeError(message[1])
        if tag == "result":
            _, result, action, physical = message
            assert result["action_sha256"] == command_digest(action)
            assert result["physical_sha256"] == command_digest(physical)
            return result | dict(packets=packets, event=event, reset=reset), action, physical, native, sent
        assert tag == "predict"
        _, step, current, closing, consumed = message
        assert step == len(packets) * STRIDE
        before = torch.get_rng_state()
        before_cuda = torch.cuda.get_rng_state()
        seed = 7 + step // STRIDE
        output = policy.runtime.predict_action(current, seed)
        baseline = action_packet(output)
        option = baseline
        opening = FirstOpening(closing, consumed).candidate(baseline[:, 6])
        hashes = [digest(x.tobytes()) for x in (current.image, current.wrist_image, current.proprio)]
        if opening is not None:
            assert event is None
            event = dict(packet_step=step, offset=opening, observation=hashes, coordinate_changes=False,
                         margin_changes=False, arms_same=True, closing_before_packet=closing)
            if opening > 0:
                started = time.monotonic()
                score = readout.score(encoder, current.image, current.wrist_image, current.proprio, role_task, step)
                ref = readout.reference[role_task]
                options, audit = packet_edits(baseline, opening, score.relative_xy_m, ref["center_m"], ref["radius_m"],
                                              coefficient, dict(coordinate=score.coordinate_inside_probability,
                                                                margin=score.margin_inside_probability))
                option = options[arm]
                event.update(audit, relative_xy_m=score.relative_xy_m.tolist(), seconds=time.monotonic() - started,
                             coordinate_changes=not np.array_equal(baseline, options["coordinate"]),
                             margin_changes=not np.array_equal(baseline, options["margin"]),
                             arms_same=np.array_equal(options["coordinate"], options["margin"]))
        assert torch.equal(before, torch.get_rng_state()) and torch.equal(before_cuda, torch.cuda.get_rng_state())
        packets.append(dict(step=step, seed=seed, obs=hashes, base=command_digest(baseline), sent=command_digest(option)))
        native.append(baseline)
        sent.append(option)
        pipe.send(("packet", option, opening))


def store(folder, arm, payload):
    result, actions, physical, base, sent = payload
    destination = folder / f"{arm}.npz"
    np.savez_compressed(destination, actions=actions, physical=physical, base=base, sent=sent)
    write(folder / f"{arm}.json", result | dict(arm=arm, arrays_sha256=filehash(destination)))


def run_case(cases, index, mode):
    import torch
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    allocation = live_allocation()
    job = allocation["JobId"]
    plan = read(PLAN)
    assert all(filehash(path) == checksum for path, checksum in plan["sources"].items())
    cohort = read(COHORT)
    assert plan["protected_cases_read"] == cohort["protected_cases_read"] == 0
    assert plan["cohort_sha256"] == filehash(COHORT) and filehash(SOURCE_ARCHIVE) == cohort["archive_sha256"]
    key = cases[index]
    entry = cohort["cases"][key]
    task = entry["role_task"]
    directory = HERE / f"GPU_{job}"
    directory.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR", "/tmp")) as temporary:
        temp = Path(temporary)
        encoder = FrozenGate(cohort)
        readout = ReceiverReadout(COORDS, MARGIN, SUPPORT)
        policy, fingerprint = restore_runtime(cohort, temp / "runtime")
        sources = {"native": "native"}
        with worker(temp, entry) as pipe:
            original = predict(pipe, "native", policy, encoder, readout, task, plan["motion"][str(task)])
            store(directory, "native", original)
            event = original[0]["event"] or {}
            for arm in ("coordinate", "margin"):
                if not event.get(f"{arm}_changes", False):
                    sources[arm] = "native"
                elif arm == "margin" and event["arms_same"]:
                    sources[arm] = sources["coordinate"]
                else:
                    changed = predict(pipe, arm, policy, encoder, readout, task, plan["motion"][str(task)])
                    where = event["packet_step"]
                    n = where // STRIDE
                    assert changed[0]["event"]["observation"] == event["observation"]
                    assert changed[0]["opening"]["prepacket_state"] == original[0]["opening"]["prepacket_state"]
                    np.testing.assert_array_equal(changed[1][:where], original[1][:where])
                    np.testing.assert_array_equal(changed[3][n], original[3][n])
                    store(directory, arm, changed)
                    sources[arm] = arm
                print(key, arm, sources[arm], flush=True)
        assert fingerprint(policy.runtime.model) == cohort["point"]["fingerprint"]
    write(directory / "complete.json", dict(case=key, role_task=task, mode=mode, job=job, sources=sources,
                                             lock=filehash(PLAN), protected_cases_read=0))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("pilot", "panel"))
    cli.add_argument("index", type=int)
    args = cli.parse_args()
    run_case(read(PLAN)[args.mode], args.index, args.mode)
