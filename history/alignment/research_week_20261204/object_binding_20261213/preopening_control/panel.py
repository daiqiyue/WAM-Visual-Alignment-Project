"""Run the frozen 52-case panel, reusing the loaded model and scoring geometry."""

from argparse import ArgumentParser
from contextlib import contextmanager
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import traceback
from zipfile import ZipFile

import numpy as np

from anchor_replay import initial
from continue_native import filehash, restore_runtime, write
from evaluate import COHORT, COORDS, HERE, MARGIN, PLAN, SUPPORT, execute, predict, store
from gate import ASSETS, FIRST, FrozenGate
from packet import STRIDE
from receiver_decision import ReceiverReadout
from restart_registry import SOURCE_ARCHIVE, read


TRANSPORT = HERE / "panel_transport.json"
DESTINATION = ASSETS / "preopening_control_dec14"
CAP = 400_000_000_000
RESERVATION = 32 * 1024**2


class GeometryTrace:
    """Record poses after steps for scoring only. Delegate simulator calls unchanged."""

    def __init__(self, env):
        self._wrapped = env
        self.samples = []

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    def step(self, action):
        output = self._wrapped.step(action)
        roles = self._wrapped.env.object_states_dict
        item = np.asarray(roles[FIRST[1]].get_geom_state()["pos"])
        plate = np.asarray(roles[FIRST[2]].get_geom_state()["pos"])
        self.samples.append((item - plate).tolist())
        return output


class ScoringPipe:
    """Attach measured geometry exclusively to the completed result message."""

    def __init__(self, pipe, environment):
        self.pipe = pipe
        self.environment = environment

    def recv(self):
        return self.pipe.recv()

    def send(self, message):
        if message[0] != "result":
            self.pipe.send(message)
            return
        tag, result, actions, physical = message
        trace = self.environment().samples
        assert len(trace) == len(actions) + 10
        opening = result["opening"]
        geo = None
        if opening is not None:
            stop = opening["executed"]
            start = opening["scheduled"] // STRIDE * STRIDE
            geo = dict(packet_start=trace[9 + start], before_opening=None if stop is None else trace[9 + stop],
                       contact_bits_before_opening=None if stop is None else int(physical[stop, 0]),
                       terminal=trace[-1])
        self.pipe.send((tag, result | dict(scoring_geometry=geo), actions, physical))


def renderer(pipe, folder, entry):
    from expanded_plus.environment import bind_renderer

    try:
        _, factory = bind_renderer(folder / "egl")
        with ZipFile(SOURCE_ARCHIVE) as archive:
            state = initial(archive, entry["item"])
        holder = []

        def measured_factory(*args, **kwargs):
            proxy = GeometryTrace(factory(*args, **kwargs))
            holder[:] = [proxy]
            return proxy

        scored = ScoringPipe(pipe, lambda: holder[0])
        pipe.send(("ready", None))
        while pipe.recv() == "execute":
            execute(scored, measured_factory, entry["item"], state, entry["role_task"])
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


def run_one(directory, entry, paths, encoder, readout, policy, coefficient, folder):
    from verify import validate_result

    sources = {"native": "native"}
    task = entry["role_task"]
    reference = readout.reference[task]
    recorded = {}

    def obtain(arm):
        if (directory / f"{arm}.json").exists():
            report, actions, _ = validate_result(directory, arm, paths, task, reference)
            recorded[arm] = report, actions
            return
        pending = directory / f"{arm}.npz"
        if pending.exists():
            pending.rename(directory / f"{arm}.interrupted_{os.environ['SLURM_JOB_ID']}.npz")
        data = predict(pipe, arm, policy, encoder, readout, task, coefficient)
        store(directory, arm, data)
        recorded[arm] = data[0], data[1]

    with worker(folder, entry) as pipe:
        obtain("native")
        original, native_actions = recorded["native"]
        event = original["event"] or {}
        for arm in ("coordinate", "margin"):
            if not event.get(f"{arm}_changes", False):
                sources[arm] = "native"
            elif arm == "margin" and event["arms_same"]:
                sources[arm] = sources["coordinate"]
            else:
                obtain(arm)
                result, actions = recorded[arm]
                n = event["packet_step"]
                assert result["event"]["observation"] == event["observation"]
                assert result["opening"]["prepacket_state"] == original["opening"]["prepacket_state"]
                np.testing.assert_array_equal(actions[:n], native_actions[:n])
                assert result["packets"][n // STRIDE]["base"] == original["packets"][n // STRIDE]["base"]
                sources[arm] = arm
    return sources


def run(shard):
    import torch
    from v499_authorized_ice_evaluation.dispatch import parse_allocation
    from verify import validate_case

    job_id = os.environ["SLURM_JOB_ID"]
    array_id = os.environ["SLURM_ARRAY_JOB_ID"]
    task_id = os.environ["SLURM_ARRAY_TASK_ID"]
    assert all(x.isdecimal() for x in (job_id, array_id, task_id))
    assert shard == int(task_id)
    # The array leader's numeric ID alone can return several records.
    raw = subprocess.check_output(["scontrol", "show", "job", "-o", f"{array_id}_{task_id}"], text=True)
    assert len(raw.splitlines()) == 1
    allocation = parse_allocation(raw, job_id)
    job = allocation["JobId"]
    task = os.environ["SLURM_ARRAY_TASK_ID"]
    plan, cohort, bench = read(PLAN), read(COHORT), read(TRANSPORT)
    assert all(filehash(path) == checksum for path, checksum in (plan["sources"] | bench["sources"]).items())
    assert filehash(COHORT) == plan["cohort_sha256"]
    assert cohort["archive_sha256"] == bench["verified_archive_sha256"]
    assert plan["protected_cases_read"] == cohort["protected_cases_read"] == bench["protected_cases_read"] == 0
    assert bench["shared_bytes"] + RESERVATION < CAP
    cases = bench["shards"][shard]
    assert len(cases) == len(set(cases)) and set(cases) <= set(plan["panel"])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    failures = []
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR", "/tmp")) as temp:
        root = Path(temp)
        encoder, reader = FrozenGate(cohort), ReceiverReadout(COORDS, MARGIN, SUPPORT)
        policy, fingerprint = restore_runtime(cohort, root / "runtime")
        for index, case in enumerate(cases):
            destination = DESTINATION / case
            destination.mkdir(exist_ok=True)
            entry = cohort["cases"][case]
            if (destination / "complete.json").exists():
                validate_case(destination, plan, cohort, reader.reference)
                print("REUSE", case, flush=True)
                continue
            directory = root / f"case_{index}"
            directory.mkdir()
            try:
                chosen = run_one(destination, entry, plan, encoder, reader, policy,
                                 plan["motion"][str(entry["role_task"])], directory)
                assert sum(f.stat().st_size for f in destination.iterdir()) <= RESERVATION // 56
                record = dict(case=case, role_task=entry["role_task"], mode="panel", job=job, shard=task,
                              sources=chosen, transport=filehash(TRANSPORT), lock=filehash(PLAN),
                              protected_cases_read=0)
                validate_case(destination, plan, cohort, reader.reference, pending=record)
                write(destination / "complete.json", record)
                print("DONE", case, chosen, flush=True)
            except (EOFError, BrokenPipeError):
                failures.append(case)
                path = HERE / f"renderer_error_{job}_{case}.txt"
                path.write_text(traceback.format_exc())
                print("RENDERER_ERROR", case, flush=True)
        assert fingerprint(policy.runtime.model) == cohort["point"]["fingerprint"]
    write(HERE / f"panel_attempt_{job}.json", dict(job=job, shard=shard, requested=cases, failed=failures))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("shard", type=int)
    opts = cli.parse_args()
    run(opts.shard)
