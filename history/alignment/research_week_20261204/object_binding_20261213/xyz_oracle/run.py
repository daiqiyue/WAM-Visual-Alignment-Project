"""Repeat the three archived controls before attempting the locked height contrast."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from play import play

HERE = Path(__file__).resolve().parent
ARMS = ("original_tape", "matched_pause", "horizontal_center", "xyz_lower")
TARGET = ["on", "porcelain_mug_1", "plate_1"]
CUP = ("plus_long_0233_i23", "plus_long_1708_i23", "plus_long_1771_i23",
       "plus_long_0968_i23", "plus_long_2450_i39")
EXPOSED_ARCHIVE = Path("/path/to/shared/"
                       "assets/cosmos_visual_alignment/wrist_repair_guard_dec07/fresh_long_three_arm.zip")
ARCHIVED_DIAGNOSTIC = EXPOSED_ARCHIVE.parent.parent / (
    "wide_relocalization_dec07/retained_opening_geometry_dec08.tar.xz")


def digest(value):
    return sha256(value).hexdigest()


def filehash(path):
    with Path(path).open("rb") as f:
        return sha256_file(f)


def sha256_file(handle):
    checksum = sha256()
    for block in iter(lambda: handle.read(1024**2), b""):
        checksum.update(block)
    return checksum.hexdigest()


def seal(path):
    sources = {name: filehash(HERE / name) for name in
               ("original_locked.json", "original_release.py", "play.py", "run.py", "protocol.md", "run.sbatch")}
    archived = json.loads((HERE / "original_locked.json").read_text())
    cases = {r["id"]: r for slot in archived["slots"] for r in slot if r["goal"] == TARGET}
    assert set(cases) == set(CUP) and len({r["case"]["raw_float64_sha256"] for r in cases.values()}) == 3
    assert archived["archive"] == str(EXPOSED_ARCHIVE)
    lock = dict(arms=ARMS, cases=CUP, files=sources, archive=archived["archive_sha256"],
                old_results="da052d1027024794d3a0c04cb64a922f4604bdd64e8a76f112172003d4728bcf",
                training_inputs=0, held_out_cases_read=0, new_policy_scores=0)
    with path.open("x") as f:
        json.dump(lock, f, indent=2)


def load_tape(archive, item):
    package = archive.read(item["member"])
    assert digest(package) == item["member_sha256"]
    with ZipFile(BytesIO(package)) as data:
        receipt = data.read("verified.json")
        stamp = json.loads(data.read("arm.json"))
        record = json.loads(receipt)
        assert stamp["record_sha256"] == digest(receipt)
        assert (record["case"], record["condition"], record["success"]) == (
            item["id"], item["archive_arm"], False)
        arrays = []
        for name in ("initial_sim_state.npy", "actions.npy"):
            value = data.read(name)
            assert digest(value) == record["assets"][name]
            arrays.append(np.load(BytesIO(value), allow_pickle=False))
    assert arrays[1].shape == (record["steps"], 7)
    return record, arrays


def run(plan, slot, target):
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging
    import torch

    lock = json.loads(plan.read_text())
    assert tuple(lock["arms"]) == ARMS and tuple(lock["cases"]) == CUP
    assert os.environ["SLURM_JOB_ID"] and os.environ["MUJOCO_GL"] == "disable"
    assert not torch.cuda.is_available()
    for name, expected in lock["files"].items():
        assert filehash(HERE / name) == expected, name
    assert filehash(EXPOSED_ARCHIVE) == lock["archive"]
    assert filehash(ARCHIVED_DIAGNOSTIC) == lock["old_results"]
    os.environ["LIBERO_CONFIG_PATH"] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    torch.set_num_threads(1)
    archived = json.loads((HERE / "original_locked.json").read_text())
    previous_case = CUP[slot]
    item, = [row for group in archived["slots"] for row in group if row["id"] == previous_case]
    assert item["goal"] == TARGET
    with tarfile.open(ARCHIVED_DIAGNOSTIC) as data:
        former = json.load(data.extractfile("verified.json"))["rows"][previous_case]
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR", "/tmp")) as tmp, ZipFile(EXPOSED_ARCHIVE) as tapes:
        prepare_simulator_logging(Path(tmp) / "simulator")
        from libero.libero.envs import env_wrapper

        record, (initial, tape) = load_tape(tapes, item)
        results = {}
        for condition in ARMS:
            result = play(env_wrapper.ControlEnv, item, record, initial, tape, condition)
            if condition in former["arms"]:
                old = former["arms"][condition]
                for key in ("commands_sha256", "target_terminal", "success", "steps", "prefix", "release"):
                    assert result[key] == old[key], (condition, key, result[key], old[key])
            results[condition] = result
            print(previous_case, condition, result["target_terminal"], result["success"],
                  result["detached_on_17_through_24"], flush=True)
    for key in ("state_sha", "actions_sha"):
        assert len({arm["prefix"][key] for arm in results.values()}) == 1
    with target.open("x") as f:
        json.dump(dict(case=previous_case, goal=TARGET, category=item["category"],
                       raw_start=item["case"]["raw_float64_sha256"], arms=results,
                       job=os.environ["SLURM_JOB_ID"], lock=filehash(plan)), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--slot", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.seal:
        seal(args.seal)
    else:
        run(args.plan, args.slot, args.out)
