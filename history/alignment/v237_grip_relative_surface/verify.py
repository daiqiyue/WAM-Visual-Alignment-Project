"""Independently check sealed labels, feature rows, frozen fit, and real gradients."""

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from . import prepare, readout


def run():
    base = prepare.BASE
    record = read(base / "readout_submission.json")
    job = record["job"]
    slurm_done(job)
    raw = base / f"GPU_{job}" / "completed.json"
    evidence = read(raw)
    plan = read(prepare.PLAN)
    assert evidence["plan"] == plan["identity_sha256"] == record["label_plan"] and evidence["job"] == job
    assert evidence["original_clean_only"] and evidence["weights_unchanged"] and evidence["no_oracle_policy_input"]
    assert evidence["new_updates"] == evidence["new_rollouts"] == evidence["shared_writes"] == 0
    files = {}
    sets = {}
    for split in prepare.SPLITS:
        file = raw.with_name(f"{split}.npz")
        assert sha(file) == evidence["hashes"][split]
        files[str(file)] = evidence["hashes"][split]
        with np.load(file, allow_pickle=False) as data:
            sets[split] = {k: data[k] for k in data.files}
        rows = [(r["window"], item) for r in plan["rows"][split] for item in r["tiles"]]
        for key, values in (("episodes", [w["episode_index"] for w,_ in rows]),
                            ("task", [w["task_index"] for w,_ in rows]), ("targets", [p["target"] for _,p in rows]),
                            ("tiles", [p["tile"] for _,p in rows]), ("rays", [p["ray"] for _,p in rows])):
            np.testing.assert_array_equal(sets[split][key], values)
    assert not set(sets["train"]["episodes"]) & set(sets["validation"]["episodes"])
    coeff = readout.fit(sets["train"])
    np.testing.assert_allclose(coeff["visual"], evidence["readout"], atol=1e-10, rtol=0)
    metrics = readout.score(sets["validation"], coeff)
    for scope in ("all", "near_gripper"):
        for k in readout.ARMS:
            np.testing.assert_allclose(metrics[scope]["mean_3d_distance_m"][k], evidence["metrics"][scope]["mean_3d_distance_m"][k], atol=1e-10)
    grads = evidence["gradients"]
    assert sorted(r["window"]["task_index"] for r in grads) == plan["coverage"]["train"]["tasks"]
    assert all(r["window"]["split"] == "train" and 1 <= r["direct_wrist_tiles"] <= len(r["selected_tiles"]) and
               r["model_gradient"]["depth_norm"] > 0 for r in grads)
    result = base / "verified_readout.json"
    delta = metrics["all"]["paired_vs"]
    lower_than_both_controls = all(x["episode_95_m"][1] < 0 for x in delta.values())
    if not result.exists():
        write(result, dict(utc=now(), job=job, original_clean_only=True, metrics=metrics,
                           contributions_confirmed_tasks=len(grads), candidate_improves_over_both=lower_than_both_controls,
                           new_policy_updates=0, scored_rollouts=0, sources={**files, str(raw): sha(raw), str(prepare.PLAN): sha(prepare.PLAN)}))
    print(result, metrics["all"], metrics["near_gripper"], len(grads), flush=True)


if __name__ == "__main__":
    run()
