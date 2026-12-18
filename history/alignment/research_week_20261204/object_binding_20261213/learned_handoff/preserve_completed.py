"""Relocate verified terminal artifacts to the class-private shared area."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

from research_week_20261204.joint_action_selection.preserve import CAP, TEAM, disk_use

HERE = Path(__file__).resolve().parent
SHARED = TEAM / "assets/cosmos_visual_alignment/object_binding_dec13"
STORAGE_LOCK = HERE.parents[2] / "v107_action_key_main/storage.lock"


def hashes(folder):
    contents = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Unexpected nonartifact entry {path}")
        digest = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        contents[path.name] = digest.hexdigest()
    return contents


def relocate(src, dest, expected):
    if not dest.exists():
        with tempfile.TemporaryDirectory(prefix=f".{src.name}-", dir=dest.parent) as tmp:
            staged = Path(tmp) / "verified"
            shutil.copytree(src, staged)
            assert hashes(staged) == expected
            staged.rename(dest)
    assert hashes(dest) == expected
    if src.is_symlink():
        assert src.resolve() == dest.resolve()
        return
    parked = src.with_name(f".{src.name}.verified-relocation")
    assert not parked.exists() and not parked.is_symlink()
    # Call only for completed runs whose consumers have finished opening their input paths.
    src.rename(parked)
    try:
        src.symlink_to(dest, target_is_directory=True)
    except BaseException:
        parked.rename(src)
        raise
    assert src.is_symlink() and src.resolve() == dest.resolve()
    assert hashes(src) == hashes(parked) == expected
    shutil.rmtree(parked)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--native-panel", action="store_true")
    args = parser.parse_args()
    if args.native_panel:
        assert set(args.names) <= {f"continue_GPU_{job}" for job in (7733952, 7733953, 7733954, 7733955, 7733957)}
        paths = [HERE.parent / "contact_deadline" / name for name in args.names]
        assert all((path / "verified.json").is_file() for path in paths)
        destination = SHARED / "native_panel_runs"
    else:
        assert all(name.startswith(("causal_", "probe_")) and name.rsplit("_", 1)[-1].isdigit()
                   for name in args.names)
        paths = [HERE / "runs" / name for name in args.names]
        assert all((path / "complete.json").is_file() and (path / "results.jsonl").is_file()
                   for path in paths)
        destination = SHARED / "learned_handoff_runs"
    with STORAGE_LOCK.open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        before = disk_use(TEAM)
        charge = 1_048_576 + sum(
            ((audit.stat().st_size + 4095) // 4096) * 4096
            for path in paths if not (destination / path.name).exists()
            for audit in path.iterdir()
        )
        assert before + charge < CAP, (before, charge, CAP)
        destination.mkdir(exist_ok=True)
        directory_records = {}
        for path in paths:
            dest = destination / path.name
            expected = hashes(path)
            relocate(path, dest, expected)
            directory_records[path.name] = {"destination": str(dest), "sha256_by_file": expected}
        after = disk_use(TEAM)
        assert after < CAP
        receipt = dict(before=before, bytes_after=after, cap=CAP, directories=directory_records)
        with args.receipt.open("x") as stream:
            json.dump(receipt, stream, indent=2)
            stream.write("\n")
        print(f"Verified and relocated {len(paths)} terminal folders. Shared volume {after}/{CAP} bytes.")


if __name__ == "__main__":
    main()
