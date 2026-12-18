"""Reconstruct and hash every observed prefix for a fresh-policy continuation test."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
PRIMARY_EXCLUDES = ("Clean","Language Instructions")
ARMS = ("original","clean_goal","live_goal")
SOURCE_ARCHIVE = Path("/path/to/shared/"
                      "assets/cosmos_visual_alignment/wrist_repair_guard_dec07/fresh_long_three_arm.zip")


def digest(data):
    return sha256(data).hexdigest()


def command_digest(actions):
    return digest(np.ascontiguousarray(actions,dtype=np.float64).tobytes())


def read(path):
    return json.loads(path.read_bytes())


def source_tape(archive,item):
    member = archive.read(item["member"])
    assert digest(member) == item["member_sha256"]
    with ZipFile(BytesIO(member)) as data:
        proof = data.read("verified.json")
        assert digest(proof) == json.loads(data.read("arm.json"))["record_sha256"]
        receipt = json.loads(proof)
        blob = data.read("actions.npy")
        assert digest(blob) == receipt["assets"]["actions.npy"]
        return np.load(BytesIO(blob),allow_pickle=False)


def reconstruct(tape,arm):
    executed = tape[:arm["steps"]].copy()
    for update in arm["correction"]:
        i = update["observation"]["step"]
        np.testing.assert_array_equal(executed[i,:2],update["old_xy"])
        executed[i,:2] = update["new_xy"]
    assert command_digest(executed)==arm["commands_sha256"]
    assert int(np.any(executed!=tape[:len(executed)],axis=1).sum()) == arm["changed_commands"]
    return executed


def run():
    summary = read(HERE/"verified.json")
    plan = read(HERE/"lock.json")
    assert summary["verified_all"] and summary["verified_cases"] == plan["all_starts"]
    assert digest(SOURCE_ARCHIVE.read_bytes()) == plan["archive_sha256"]
    data = []
    outcomes = Counter()
    with ZipFile(SOURCE_ARCHIVE) as archive:
        for segment in summary["segments"]:
            path = HERE/segment["archive"]
            assert digest(path.read_bytes())==segment["sha256"]
            results = read(path)
            for item,r in zip(plan["cases"][segment["slot"]],results["rows"],strict=True):
                assert r["case"]==item["case"]["case_id"]
                tape = source_tape(archive,item)
                arms = {name:reconstruct(tape,r["arms"][name]) for name in ARMS}
                opportunity = r["arms"]["original"]["opportunity"]
                endpoint = opportunity["opening"]+24 if opportunity else None
                anchors = {}
                for name,played in arms.items():
                    observed = endpoint is not None and endpoint<=len(played)
                    stable = r["arms"][name]["stable_detached"]
                    assert (stable is not None)==observed
                    if observed:
                        assert tape[opportunity["opening"],6] < 0
                    anchors[name] = dict(
                        restart_commands=endpoint if observed else None,
                        restart_prefix_sha256=command_digest(played[:endpoint]) if observed else None,
                        full_tape_sha256=command_digest(played), first_placement_verified=stable,
                        observed_source_end=len(played), terminal_success=r["arms"][name]["success"],
                    )
                if r["category"] not in PRIMARY_EXCLUDES:
                    outcomes["primary_cases"] += 1
                    if endpoint is not None and all(v["restart_commands"] is not None for v in anchors.values()):
                        outcomes["same_anchor_observed_all_arms"] += 1
                    if anchors["live_goal"]["first_placement_verified"]:
                        outcomes["live_stable_anchor"] += 1
                        if not anchors["live_goal"]["terminal_success"]:
                            outcomes["live_stable_anchor_and_incomplete"] += 1
                            if anchors["original"]["first_placement_verified"] is False:
                                outcomes["newly_stable_but_incomplete_against_original"] += 1
                data.append(dict(case=r["case"],raw_start=r["raw_start"],category=r["category"],
                                 task=r["task"],archive=r["archive"],
                                 witness_source=segment["archive"],anchors=anchors))
    assert len(data)==plan["all_starts"]
    assert sum(len(r["anchors"]) for r in data)==192
    return dict(cases=data,source_score_sha256=digest((HERE/"verified.json").read_bytes()),
                counters=dict(outcomes),physical_restarts_acquired=0,learned_policy_run=0,
                action_prefixes_verified=192,
                scope="action-byte restart registry only; future simulator states have not been restored")


if __name__ == "__main__":
    output = run()
    with (HERE/"restart_registry.json").open("x") as file:
        json.dump(output,file,indent=2,allow_nan=False)
    print(json.dumps(output["counters"],indent=2))
