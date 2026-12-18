"""Audit the existing locked measurements via Slurm's raw child IDs."""

import subprocess
import sys

from v241_proprio_grasp_feedback import measure


def main(array):
    lines = subprocess.check_output(
        ["sacct", "-X", "-n", "-P", "-j", array, "-o", "JobID,JobIDRaw,State,ExitCode"],
        text=True,
    ).splitlines()
    states = {}
    for line in lines:
        key, raw, state, status = line.split("|")
        assert key.startswith(f"{array}_") and raw.isdecimal() and raw not in states
        states[raw] = (int(key.split("_", 1)[1]), state, status)
    assert len(states) == 10 and {row[0] for row in states.values()} == set(range(10))

    def confirmed(raw):
        task, state, status = states[str(raw)]
        assert (state, status) == ("COMPLETED", "0:0")
        receipt = measure.read(measure.BASE / f"CPU_{raw}_t{task:02d}" / "completed.json")
        assert receipt["job"] == str(raw) and receipt["task"] == task

    measure.slurm_done = confirmed
    measure.summarize()


if __name__ == "__main__":
    main(sys.argv[1])
