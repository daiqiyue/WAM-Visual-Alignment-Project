"""Run the mass-preserving gallery on the existing paired clean/Plus cohort."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import SHARED, digest, now, sha, write
from v112_fresh_head_evaluation.budget import used_bytes
from v154_wrist_metric_correspondence.storage import EVAL_BYTES
from v227_clean_metric_geometry.depth import read
from v256_completed_geometry_capacity import resume
from v259_gallery_attention import development as prior, probe

from . import screen
from .attention import wrist_attention


BASE = screen.BASE
OUT = BASE / "development"
PLAN = OUT / "plan.json"
CAPACITY = BASE / "completed_allowances.json"
ASSETS = SHARED / "assets/cosmos_visual_alignment"
ORIGINAL_GALLERY = prior.ASSETS
DESTINATION = ASSETS / BASE.name / "evaluation"
FINISHED = ("v221_surface_consistency", "v223_all_reader_surface")
BASE_SNAPSHOT = resume.capacity


def freeze_allowances():
    assert not CAPACITY.exists()
    files = [Path(__file__), BASE / "DEVELOPMENT_CPU.sbatch", BASE / "DEVELOPMENT_GPU.sbatch", resume.PLAN,
             prior.BASE / "development/capacity.json"]
    evidence = {}
    for name in FINISHED:
        root = BASE.parent / name / "development"
        schedule, plan, results = [root / s for s in ("dispatch.json", "plan.json", "matched_results.json")]
        dispatch, registration, paired = map(read, (schedule, plan, results))
        assert dispatch["status"] == "both_fixed_endpoints_independently_verified"
        assert set(dispatch["jobs"]) == set(map(str, range(7)))
        assert paired["protocol"] == registration["protocol"] and len(registration["cases"]) == len(paired["candidates"]) == 140
        accepted = []
        shards = [root / f"verified_shard{i}.json" for i in range(7)]
        for i, path in enumerate(shards):
            batch = read(path)
            assert str(batch["job"]) == dispatch["jobs"][str(i)] and batch["eval_plan_sha256"] == registration["identity_sha256"]
            assert len(batch["rows"]) == 20
            accepted.extend((r["case_id"], r["success"]) for r in batch["rows"])
        assert accepted == [(r["case_id"], r["success"]) for r in paired["candidates"]]
        assert [k for k, _ in accepted] == registration["cases"]
        jobs = {dispatch["cpu_job"], *dispatch["jobs"].values()}
        resume.validate_terminal(jobs)
        occupied = used_bytes(ASSETS / name / "evaluation")
        assert 0 < occupied < EVAL_BYTES
        evidence[name] = dict(terminal_jobs=sorted(jobs), verified_trials=140, measured=occupied, unused=EVAL_BYTES-occupied)
        files.extend((schedule, plan, results, *shards))
    p = dict(utc=now(), only_unused_evaluation_allowance=True, actual_files_retained=True,
             evidence=evidence, sources={str(f): sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(CAPACITY, p)
    print(p["identity_sha256"], {k: v["unused"] for k, v in evidence.items()}, flush=True)


def capacity(plan, branch):
    p = read(CAPACITY)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["only_unused_evaluation_allowance"] and p["actual_files_retained"]
    assert all(sha(f) == h for f, h in p["sources"].items())
    state = BASE_SNAPSHOT(plan, branch)
    credit = {}
    for name, evidence in p["evidence"].items():
        resume.validate_terminal(set(evidence["terminal_jobs"]))
        remaining = max(0, EVAL_BYTES-used_bytes(ASSETS / name / "evaluation"))
        recorded = state["other_native_branch_remaining_capacity"][name]
        credit[name] = min(remaining, recorded, evidence["unused"])
    gallery_remaining = max(0, EVAL_BYTES-used_bytes(ORIGINAL_GALLERY))
    state["first_gallery_remaining"] = gallery_remaining
    state["additional_finished_unused_eval"] = credit
    state["before_gallery_and_additional_credit"] = state["projected_bytes"]
    state["projected_bytes"] += gallery_remaining - sum(credit.values())
    state["admitted"] = (not state["unregistered_project_writers"] and
                         state["allocated_unique_inode"] <= state["limit"] and state["projected_bytes"] <= state["limit"])
    return state


def run(shard):
    result = read(BASE / "verified.json")
    comparison = read(BASE / "comparison.json")
    assert result["plan"] == comparison["plan"] and result["source"] == comparison["clean_source"]
    if not result["clean_screen_passed"]:
        assert shard is None and not PLAN.exists()
        OUT.mkdir(exist_ok=True)
        write(OUT / "not_run.json", dict(utc=now(), reason="prelocked clean action screen did not pass", new_rollouts=0))
        return
    with (patch.multiple(prior, BASE=BASE, OUT=OUT, PLAN=PLAN, ASSETS=DESTINATION,
                         ARM="gallery_mass_preserving", wrist_bias=wrist_attention),
          patch.multiple(probe, BASE=BASE, PLAN=screen.PLAN), patch.object(resume, "capacity", capacity)):
        prior.execute(shard)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--freeze-capacity", action="store_true")
    cli.add_argument("--shard", type=int, choices=range(7))
    args = cli.parse_args()
    freeze_allowances() if args.freeze_capacity else run(args.shard)
