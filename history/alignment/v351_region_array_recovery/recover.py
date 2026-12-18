"""Recover exact regional smoke states using validated Slurm array identities."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
from unittest.mock import patch

from v166_clean_object_motion_readout.probe import slurm_done
from v350_target_region_full import experiment as original


BASE = Path(__file__).resolve().parent
ARRAY = "7234449"
OLD_BASE = original.BASE


def smoke_mapping(arm):
    i = original.schedule.ARMS.index(arm)
    element = f"{ARRAY}_{i}"
    counters = subprocess.check_output(
        ["sacct", "-n", "-X", "-P", "-j", element, "--format=JobID,JobIDRaw,State,ExitCode"],
        text=True).strip().splitlines()
    old = original.read(original.schedule.BASE / "verified_smoke.json")
    raw = old["arms"][arm]["job"]
    assert counters == [f"{element}|{raw}|COMPLETED|0:0"]
    return element, raw


def run(arm):
    element, raw = smoke_mapping(arm)

    def scheduler_check(job):
        if str(job) == raw:
            assert smoke_mapping(arm) == (element, raw)
        else:
            slurm_done(job)

    with patch.object(original.train, "slurm_done", scheduler_check):
        original.run(arm)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify", "dispatch", "score"))
    parser.add_argument("arm", choices=original.schedule.ARMS)
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    with patch.object(original, "BASE", BASE):
        if args.stage == "score":
            assert len(args.args) == 2 and args.args[0] == original.evaluate.ARM
            with original.branch(args.arm):
                original.evaluate.score(int(args.args[1]))
        else:
            operations = {"run": run, "verify": original.verify, "dispatch": original.dispatch}
            operations[args.stage](args.arm, *args.args)
