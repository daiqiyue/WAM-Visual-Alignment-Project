"""Recover missing cases with per-case renderer processes and the original gates."""
from argparse import ArgumentParser
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

from causal_continue import ARMS, CONTROL_LOCK, branch, decisions
from continue_native import filehash, read, restore_runtime, write
from gate import FrozenGate
from restart_registry import SOURCE_ARCHIVE
from run import LOCK, RESULTS, loaded_rows, matched_parity, run_request, spawn_worker, write_row


def retry(slot, reference, prior, only):
    import torch
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    job = live_allocation()["JobId"]
    plan = read(LOCK)
    control = read(CONTROL_LOCK)
    assert filehash(LOCK) == control["probe_lock"] and plan["protected_cases_read"] == 0
    assert all(filehash(p) == h for p, h in (plan["sources"] | control["sources"]).items())
    assert filehash(SOURCE_ARCHIVE) == plan["archive_sha256"]
    selection = plan["case_groups"][slot]
    outside = loaded_rows(reference, "probe")
    done = loaded_rows(prior, "continue")
    assert not set(only) - set(selection) and set(selection) <= set(outside)
    unfinished = [case for case in selection if case not in done and (not only or case in only)]
    out = RESULTS / f"causal_{job}"
    out.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    failures = []
    completed = []
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR", "/tmp")) as folder:
        temp = Path(folder)
        gate = FrozenGate(plan)
        write(out / "feature_parity.json", matched_parity(gate, plan["parity"]))
        policy, fingerprint = restore_runtime(plan, temp / "runtime")
        for index, case in enumerate(unfinished):
            renderer = temp / str(index)
            renderer.mkdir()
            try:
                with spawn_worker(renderer, {case: plan["cases"][case]}) as pipe:
                    print("REPLAY", case, flush=True)
                    fixed, _ = run_request(pipe, (case, "probe", "original", None, None), gate=gate)
                    cuts = decisions(fixed, plan)
                    arms = {"pose": branch(case, "pose", cuts["pose"], fixed, policy, pipe, out)}
                    if cuts["pose"] == cuts["visual"]:
                        arms["visual"] = dict(arms["pose"], reuse="pose", condition="visual")
                    else:
                        arms["visual"] = branch(case, "visual", cuts["visual"], fixed, policy, pipe, out)
            except (EOFError, BrokenPipeError):
                failures.append(case)
                write_row(out / "infrastructure_errors.jsonl", dict(case=case, error=traceback.format_exc()))
                continue
            row = dict(case=case, arms=arms, cuts=cuts, matched_replay=fixed,
                       reference_probe_cuts=decisions(outside[case]["branches"]["original"], plan),
                       lock=filehash(LOCK), control_lock=filehash(CONTROL_LOCK))
            assert set(arms) == set(ARMS)
            write_row(out / "results.jsonl", row)
            completed.append(case)
            print("DONE", case, cuts, flush=True)
        assert fingerprint(policy.runtime.model) == plan["point"]["fingerprint"]
    filename = "attempt.json" if failures else "complete.json"
    write(out / filename, dict(job=job, slot=slot, intended=unfinished, completed=completed,
                              infrastructure_failures=failures, lock=filehash(LOCK),
                              control_lock=filehash(CONTROL_LOCK), source=filehash(Path(__file__)),
                              protected_cases_read=0))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("slot")
    parser.add_argument("--reference", nargs="+", type=Path, required=True)
    parser.add_argument("--prior", nargs="*", type=Path, default=[])
    parser.add_argument("--only", nargs="*", default=[])
    args = parser.parse_args()
    assert args.slot in ("0", "1", "2", "3")
    retry(int(args.slot), args.reference, args.prior, args.only)
