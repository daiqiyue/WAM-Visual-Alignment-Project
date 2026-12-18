"""Recheck archived frame identity, restore receipts and held background diagnostic scores."""

import sys

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import measure
from v249_background_target_localization.audit import scope
from .render_and_score import BASE, inputs


def verify(gpu, snap):
    p, fixed, _, receipt = inputs(snap)
    slurm_done(gpu)
    path = BASE/f"GPU_{gpu}"/"completed.json"
    observed = read(path)
    assert observed["plan"] == p["identity_sha256"] and observed["snapshot_sha256"] == receipt["snapshot_sha256"]
    assert observed["same_pose_camera_and_true_mask"] and not observed["plus_images_or_features_retained"]
    assert observed["new_scored_rollouts"] == observed["new_training_updates"] == observed["shared_writes"] == 0
    stages = list(map(str,p["two_fixed_contact_leads"]))
    rows, evidence = observed["results"], {}
    assert set(rows) == {f"{key}:{t}" for key in fixed["matched_pairs"] for t in stages}
    for name,h in observed["sources"].items():
        assert sha(name) == h
        row = read(name)
        assert row["frozen_plan"] == p["identity_sha256"] and row["start_exact"]
        evidence[row["case"]] = row
    assert set(evidence) == set(fixed["matched_pairs"]) | set(fixed["episodes"])
    for k,r in rows.items():
        case,t = k.split(":")
        clean = fixed["matched_pairs"][case]
        assert r["case"] == case and r["paired_clean"] == clean and r["lead"] == int(t)
        assert r["task"] == fixed["episodes"][clean]["task"]
        a,b = [evidence[x]["frames"][t] for x in (clean,case)]
        assert all(a[k]==b[k] for k in ("frame","archive_state_hash","exact_physics_hash","proprio","mask","cameras"))
        assert a["rgb"] != b["rgb"]
        assert a["archive_state_hash"] == receipt["rows"][clean]["state_hashes"][str(a["frame"])]
        assert a["proprio"] == receipt["rows"][clean]["proprio_hashes"][str(a["frame"])]
        assert all(0 <= x["archived_state_max_abs"] <= 1e-10 for x in (a,b))
        assert all(evidence[key]["command_prefix_steps"] == fixed["episodes"][clean]["frames"][-1] for key in (clean,case))
        assert all(evidence[key]["command_source_sha256"] == fixed["sources"][fixed["episodes"][clean]["actions"]] for key in (clean,case))
        assert all(r["views"][view]["prior"]["argmax_drift_px"] == 0 for view in measure.CAMERAS)
    scores = {view:{t:scope([r for r in rows.values() if r["lead"]==int(t)],view) for t in stages} for view in measure.CAMERAS}
    out = BASE/"verified.json"
    assert not out.exists()
    write(out,dict(utc=now(),status="completed",plan=p["identity_sha256"],source_sha256=sha(path),scores=scores,
                   scoring_pairs=len(rows),source_clean_rollouts=len(fixed["episodes"]),
                   clean_training_only=True,new_policy_updates=0,new_scored_rollouts=0,plus_training_assets=0))
    print(scores,flush=True)


if __name__ == "__main__":
    verify(sys.argv[1],sys.argv[2])
