"""Resume the three fixed direct evaluations with corrected shared storage accounting."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from unittest.mock import patch

from v33.common import SHARED, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v112_fresh_head_evaluation.budget import used_bytes
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v166_clean_object_motion_readout.probe import slurm_done
from v221_surface_consistency import development as surface
from v227_clean_metric_geometry.depth import read
from v237_grip_relative_surface import production as grip
from v282_placement_policy import finalize as object_final, production as placement
from v285_release_policy import finalize as release_final, production as release
from v288_residual_release_policy import capacity as ledger, finalize as residual_final, production as residual
from v289_observation_refresh import publish as refresh_publication
from v290_overlap_action_fusion import closed_loop as fusion

BASE = Path(__file__).resolve().parent
BRANCHES = {"object": placement, "release": release, "residual": residual}
ORIGINAL_CAPACITY = ((placement, placement.capacity), (release, release.capacity), (ledger, ledger.capacity))
GRIP_ASSETS = SHARED / "assets/cosmos_visual_alignment/v237_grip_relative_surface"
SUBMISSIONS = BASE / "submissions.json"


def room(exclude=None):
    # The evaluator temporarily rebinds the v237 production module to its new
    # policy. The legacy ledger must still measure the completed v237 archive.
    with (
        patch.object(grip, "ASSETS", GRIP_ASSETS),
        patch.object(placement, "capacity", ORIGINAL_CAPACITY[0][1]),
        patch.object(release, "capacity", ORIGINAL_CAPACITY[1][1]),
        patch.object(ledger, "capacity", ORIGINAL_CAPACITY[2][1]),
    ):
        state = ledger.capacity()
    launch = read(SUBMISSIONS)
    remaining = {}
    for name, branch in BRANCHES.items():
        assets = SHARED / "assets/cosmos_visual_alignment" / launch[name]["asset_basename"]
        if name == exclude:
            continue
        occupied = used_bytes(assets / "training/checkpoint_15000.pt.gz")
        verified = branch.BASE.parent / launch[name]["asset_basename"] / "development/candidate_summary.json"
        finished = verified.is_file() and observe(launch[name]["dispatch"]) == ("COMPLETED", "0:0")
        if finished:
            assert read(verified)["scores"]["OOD"]["trials"] == 120
            assert occupied > 0
        remaining[name] = 0 if finished else (
            max(0, TRAIN_BYTES - occupied) + max(0, EVAL_BYTES - used_bytes(assets / "evaluation"))
        )
    projected = (state["projected_bytes"] - state["outstanding_object_commitment"]
                 - state["outstanding_release_budget"] + sum(remaining.values()))
    state.update(projected_bytes=projected, fixed_recovery_remaining=remaining, own_publication_budget=exclude,
                 admitted=(not state["unregistered_project_writers"]
                           and state["allocated_unique_inode"] <= state["limit"] and projected <= state["limit"]))
    # The current ledger had already retired the completed mass arm. The old
    # placement finalizer subtracts this field before checking its midpoint.
    state["mass_remaining"] = 0
    return state


def dispatch(name):
    branch = BRANCHES[name]
    launch = read(SUBMISSIONS)[name]
    slurm_done(launch["training"])
    slurm_done(launch["verification"])
    assert all(sha(p) == h for p, h in launch["sources"].items())
    original = surface.publish

    def publish(point):
        with patch.object(surface.contact, "room", partial(room, exclude=name)):
            return original(point)

    with patch.object(surface, "publish", publish):
        branch.development(None)


def recovered_read(path):
    data = read(path)
    launch = read(SUBMISSIONS)
    for name, branch in BRANCHES.items():
        if Path(path) == branch.OUT / "submission.json":
            return dict(data, direct_job=launch[name]["dispatch"], finalize_job=launch[name]["finalize"])
    return data


def finalize(name):
    module, run, capacity_module = {
        "object": (object_final, object_final.finalize, placement),
        "release": (release_final, release_final.main, release),
        "residual": (residual_final, residual_final.finalize, ledger),
    }[name]
    with patch.object(module, "read", recovered_read), patch.object(capacity_module, "capacity", room):
        run()


def publish(name):
    launch = read(SUBMISSIONS)
    with patch.object(ledger, "capacity", room):
        if name == "refresh":
            with patch.object(refresh_publication, "read", recovered_read):
                refresh_publication.publish(launch["refresh"]["audit"])
        else:
            slurm_done(launch["refresh"]["publication"])
            fusion.publish(launch["fusion"]["audit"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dispatch", "finalize", "publish"))
    parser.add_argument("branch")
    args = parser.parse_args()
    {"dispatch": dispatch, "finalize": finalize, "publish": publish}[args.stage](args.branch)


if __name__ == "__main__":
    main()
