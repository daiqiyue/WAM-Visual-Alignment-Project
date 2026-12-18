"""Lock parameters and the existing exposed case identifiers before policy execution."""

from pathlib import Path

import numpy as np

from continue_native import filehash, write
from gate import ASSETS
from packet import FirstOpening, action_packet, packet_edits
from restart_registry import read


HERE = Path(__file__).resolve().parent


def check():
    history = FirstOpening()
    for _ in range(8):
        history.execute(1)
    assert history.candidate([-1] * 8) == 0
    history.execute(-1)
    assert history.candidate([1] * 7 + [-1]) is None
    raw = np.zeros((8, 7))
    raw[3:, 6] = 1
    original = action_packet(raw)
    history = FirstOpening(5)
    assert history.candidate(original[:, 6]) == 3
    options, audit = packet_edits(original, 3, [.02, .01], [0, 0], .004, .008, {"coordinate": .2, "margin": .8})
    np.testing.assert_array_equal(options["margin"], original)
    np.testing.assert_array_equal(options["coordinate"][:, 2:], original[:, 2:])
    np.testing.assert_array_equal(options["coordinate"][3:], original[3:])
    assert np.max(np.linalg.norm(audit["actual_command_delta"]["coordinate"], axis=1)) <= .4 + 1e-8
    for x in original[:, 6]:
        history.execute(x)
    assert history.consumed


def freeze():
    check()
    parent = HERE.parent
    lock = parent / "learned_handoff/locked.json"
    cohort = read(lock)
    pilot = cohort["pilot"]
    panel = sorted(set(cohort["cases"]) - set(pilot))
    assert len(pilot) == 4 and len(panel) == 52 and len(set(pilot + panel)) == 56
    original_motion = parent / "contact_deadline/clean_motion.json"
    m = read(original_motion)
    assert m["fit_task_is_excluded"] and m["plus_inputs"] == 0
    motion = {str(x["task"]): x["coefficient_m_per_unit"] for x in m["comparisons"] if x["horizon"] == 8}
    files = [lock, original_motion, parent / "pose_matched/receiver_decision.py",
             parent / "pose_matched/placement_support_7736846.json"]
    files.extend(HERE / f for f in ("packet.py", "evaluate.py", "evaluate.sbatch", "timing.py",
                                   "freeze.py", "protocol.md", "clean_timing.json"))
    for folder in ("placement_coords_strong_7737272", "placement_margin_7736915"):
        files.extend(ASSETS / folder / f for f in ("verified.json", "heads.pt", "independent.json"))
    write(HERE / "locked.json", dict(pilot=pilot, panel=panel, cohort_sha256=filehash(lock),
                                     protected_cases_read=0, motion=motion,
                                     sources={str(f.resolve()): filehash(f) for f in files}))
    print("Causal gripper clock and action-cap checks passed. Four pilot and 52 later cases locked.")


if __name__ == "__main__":
    freeze()
