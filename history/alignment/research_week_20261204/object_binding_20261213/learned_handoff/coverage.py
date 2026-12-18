"""Independently count action-armed release opportunities on the fixed original tapes."""
from collections import Counter
from zipfile import ZipFile

from continue_native import filehash, write
from gate import HERE, ReleaseWindow
from restart_registry import SOURCE_ARCHIVE, command_digest, read, source_tape

lock = HERE / "locked.json"
spec = read(lock)
assert filehash(SOURCE_ARCHIVE) == spec["archive_sha256"]
cases = {}
with ZipFile(SOURCE_ARCHIVE) as archive:
    for key, case in spec["cases"].items():
        tape = source_tape(archive, case["item"])
        expected = case["registry"]["anchors"]["original"]
        assert command_digest(tape) == expected["full_tape_sha256"]
        gate = ReleaseWindow()
        opportunities = []
        for step, action in enumerate(tape):
            if gate.eligible(step):
                opportunities.append(step)
            gate.advance(action[6])
        cases[key] = dict(category=case["item"]["case"]["category"], steps=len(tape),
                          possible_frame_steps=opportunities)

summary = Counter()
for case in cases.values():
    category = case["category"]
    summary[category,"n"] += 1
    summary[category,"eligible"] += bool(case["possible_frame_steps"])
    summary[category,"frames"] += len(case["possible_frame_steps"])
stats = {name:{k:summary[name,k] for k in ("n","eligible","frames")} for name,_ in summary}
write(HERE/"original_action_release_coverage.json",dict(lock=filehash(lock),groups=stats,cases=cases,
                                                       protected_cases_read=0))
print(stats)
