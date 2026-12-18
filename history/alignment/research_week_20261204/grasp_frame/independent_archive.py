"""Preserve verified evidence for the independent official Long comparison."""

import json
from pathlib import Path

from ..grasp_handoff.archive import digest, publish


HERE = Path(__file__).resolve().parent
ARMS = ("native", "router", "pinch_proprio_xyz")
RECEIPT = "independent_shared_receipt.json"


def evidence(base):
    result = base / "independent_verified.json"
    lock_path = base / "independent_lock.json"
    table = base / "independent_paired.csv"
    result_data = json.loads(result.read_bytes())
    lock = json.loads(lock_path.read_bytes())
    identity = digest(lock_path)
    assert result_data["lock"] == identity
    assert result_data["paired_csv"] == digest(table)
    assert result_data["policy_rollouts"] == lock["planned_policy_rollouts"] == 480
    assert result_data["plus_training_inputs"] == lock["plus_training_inputs"] == 0

    physical = Path(lock["physical"])
    manifest = base / "fresh_reservation.json"
    assert physical.is_relative_to(base)
    assert all(digest(path) == lock["sources"][str(path)] for path in (manifest, physical))
    files = {str(path): digest(path) for path in (result, table, manifest, physical)}
    files[str(lock_path)] = identity
    cases = set()
    trials = set()
    for row in result_data["rows"]:
        case = row["case"]
        assert case not in cases and case in lock["records"]
        cases.add(case)
        assert set(row["receipts"]) == set(ARMS)
        for arm, name in row["receipts"].items():
            receipt = Path(name)
            branch = receipt.relative_to(base / "independent_runs")
            assert branch.parts[1] == case and receipt.name == "verified.json"
            assert receipt not in trials
            trials.add(receipt)
            record = json.loads(receipt.read_bytes())
            assert record["case"] == case and record["execution"] == identity
            assert record["method"] == arm and int(record["success"]) == row[arm]
            assert record["checkpoint"] == lock["checkpoint"]["digest"]
            files[name] = digest(receipt)
            for asset, sha256 in record["assets"].items():
                files[str(receipt.with_name(asset))] = sha256
            if arm == "pinch_proprio_xyz":
                effect = receipt.with_name("grasp_effect.json")
                assert json.loads(effect.read_bytes()) == row["grasp_effect"]
                files[str(effect)] = digest(effect)
    assert cases == set(lock["records"]) and len(trials) == 480
    return files


if __name__ == "__main__":
    publish(HERE, evidence(HERE), "independent_grasp_frame_dec06", RECEIPT,
            reserved_bytes=512_000_000)
