"""Publish and directly score the frozen surface-aligned endpoint."""

from argparse import ArgumentParser
import shutil
from pathlib import Path
from unittest.mock import patch

from v33.common import ROOT, SHARED, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v110_key_selected_evaluation.dispatch_ood import observe
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer as renderer
from v133_new_visual_motion import development as runner
from v154_wrist_metric_correspondence import compact_video
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v166_clean_object_motion_readout.probe import read, slurm_done
from v173_full_motion_alignment.development import scoped_budget
from v216_contact_direct import production as contact
from v216_contact_direct.live_readback import json_lines

from .train import ARM, BASE, LAST, OUT as TRAIN, checked as training_plan


OUT = BASE/"development"
PLAN = OUT/"plan.json"
ASSETS = SHARED/"assets/cosmos_visual_alignment/v221_surface_consistency"
PARENT_READBACK = contact.PARENT_EVAL


def publish(point):
    proof = point["receipt"]
    staged = Path(proof["path"])
    assert proof["exact_training_resume_available"] and sha(staged) == proof["sha256"]
    dest = ASSETS/"training"/f"checkpoint_{LAST}.pt.gz"
    assert proof["bytes"]+4096 <= TRAIN_BYTES
    if dest.exists():
        assert dest.stat().st_size == proof["bytes"] and sha(dest) == proof["sha256"]
    else:
        with storage_snapshot_lock():
            actual = contact.room()
            own = (max(0, TRAIN_BYTES-used_bytes(ASSETS/"training")) +
                   max(0, EVAL_BYTES-used_bytes(ASSETS/"evaluation")))
            forecast = actual["projected_bytes"]+own
            write(OUT/"team_capacity.json", dict(utc=now(), reserved=own, projected=forecast, cap=contact.TEAM_LIMIT, baseline=actual))
            assert actual["admitted"] and forecast <= contact.TEAM_LIMIT
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(".gz.partial")
            with staged.open("rb") as source, temp.open("xb") as target:
                try:
                    shutil.copyfileobj(source, target, length=8<<20)
                    target.flush()
                    assert sha(temp) == proof["sha256"]
                except BaseException:
                    temp.unlink()
                    raise
            temp.replace(dest)
    assert sha(dest) == proof["sha256"]
    return dict(point, receipt=dict(proof, path=str(dest)))


def freeze(job):
    plan = training_plan()
    manifest, protocol = reference.checked()
    assert manifest["case_ids"] == plan["cases"] and protocol["identity_sha256"] == plan["protocol"]
    slurm_done(job)
    source = TRAIN/f"GPU_{job}"/"completed.json"
    result = read(source)
    assert result["plan"] == plan["identity_sha256"] and result["job"] == job
    assert result["new_updates"] == plan["new_updates"] == 5000
    assert result["original_clean_only"] and result["no_teacher_in_policy"] and result["shared_writes"] == 0
    assert result["coverage"]["unique_episodes"] == 308 and result["coverage"]["split"] == "train"
    trace = source.with_name("updates.jsonl")
    assert sha(trace) == result["updates_sha256"]
    for actual, spec in zip(json_lines(trace), plan["schedule"], strict=True):
        assert (actual["step"], actual["key"]) == (spec["index"]+1, spec["reference"]["key"])
        assert (actual["auxiliary"] is None) == (spec["surface"] is None)
    selected = result["point"]
    assert selected["step"] == LAST and selected["full_restore_exact"]
    assert sha(selected["validation"]) == selected["validation_sha256"]
    point = publish(selected)
    paths = (Path(__file__), BASE/"DEVELOPMENT_GPU.sbatch", source, renderer.CONTRACT, reference.MANIFEST,
             ROOT/"alignment/cosmos_eval_shard.py")
    out = dict(utc=now(), cases=plan["cases"], protocol=plan["protocol"], training_plan=plan["identity_sha256"],
               point=point, clean_fixture=manifest["fixtures"]["clean_t00_i07"],
               renderer=renderer.checked(renderer.CONTRACT)["identity_sha256"], sources={str(p): sha(p) for p in paths})
    out["identity_sha256"] = digest(out)
    write(PLAN, out)


def candidate_rows(plan):
    proof = read(OUT/"dispatch.json")
    rows, sources = [], {}
    for shard in range(7):
        path = OUT/f"verified_shard{shard}.json"
        item = read(path)
        assert item["eval_plan_sha256"] == plan["identity_sha256"] and item["job"] == proof["jobs"][str(shard)]
        assert observe(item["job"]) == ("COMPLETED", "0:0") and len(item["rows"]) == 20
        assert all(r["checkpoint_sha256"] == plan["point"]["receipt"]["sha256"] for r in item["rows"])
        rows.extend(item["rows"])
        sources[str(path)] = sha(path)
    assert [r["case_id"] for r in rows] == plan["cases"]
    return rows, sources


def summarize_candidate(plan):
    rows, qualified = candidate_rows(plan)
    scores = {}
    for name in ("Clean","OOD","Light Conditions","Background Textures","Sensor Noise"):
        scope = [r for r in rows if r["category"] == name or (name == "OOD" and r["suite"] == "plus")]
        scores[name] = dict(successes=sum(r["success"] for r in scope), trials=len(scope))
    write(OUT/"candidate_summary.json", dict(utc=now(), scores=scores, jobs=qualified, protocol=plan["protocol"]))


def pair():
    plan = read(PLAN)
    candidate, sources = candidate_rows(plan)
    trained = training_plan()
    controls = read(contact.OUT/"submission.json")
    assert controls["training"] == trained["matched_training_array"] and controls["plan"] == trained["matched_plan"]
    slurm_done(controls["evaluators"]["matched_native"])
    native = []
    folder = contact.BASE/"development/matched_native"
    baseline = read(folder/"dispatch.json")
    assert baseline["status"] == "both_fixed_endpoints_independently_verified"
    for shard in range(7):
        path = folder/f"verified_shard{shard}.json"
        part = read(path)
        assert str(part["job"]) == str(baseline["jobs"][str(shard)])
        slurm_done(part["job"])
        native.extend(part["rows"])
        sources[str(path)] = sha(path)
    original = read(PARENT_READBACK)
    assert original["complete_protocol"] and original["protocol"] == plan["protocol"]
    assert original["checkpoints"]["candidate"] == trained["checkpoint"]["receipt"]["sha256"]
    sources[str(PARENT_READBACK)] = sha(PARENT_READBACK)
    parent = [dict(r, arm="v184_10k", success=r["candidate"]) for r in original["rows"]]
    metrics = {}
    for ctrl in (native, parent):
        label, = {r["arm"] for r in ctrl}
        for a, b in zip(ctrl, candidate, strict=True):
            assert all(a[key] == b[key] for key in ("case_id","task_index","suite","category",
                                                     "perturbation","init_state_id","policy_seed","protocol_sha256"))
        metrics[label] = {}
        for name in ("Clean","OOD","Light Conditions","Background Textures","Sensor Noise"):
            values = [r for r in (*ctrl,*candidate) if r["category"] == name or (name == "OOD" and r["suite"] == "plus")]
            metrics[label][name] = dict(**paired(values,label,ARM), task_cluster_95pp=cluster_interval(values,label,ARM),
                                        successes={arm: sum(r["success"] for r in values if r["arm"] == arm)
                                                   for arm in (label,ARM)})
    path = OUT/"matched_results.json"
    assert not path.exists()
    write(path, dict(utc=now(), protocol=plan["protocol"], one_seed_exposed_development=True, metrics=metrics,
                     source_sha256=sources, candidates=candidate, matched=native))


def execute(shard):
    with patch.multiple(runner, BASE=BASE, OUT=OUT, PLAN=PLAN, ARM=ARM, ASSET_ROOT=ASSETS/"evaluation",
                        LAST=LAST, TRAIN=TRAIN, EVAL_BYTES=EVAL_BYTES, fit_plan=training_plan, freeze=freeze,
                        summarize=summarize_candidate, NODES=("compute-node",), Budget=scoped_budget):
        if shard is None:
            runner.dispatch()
            assert (OUT/"candidate_summary.json").exists()
        else:
            with patch.object(renderer,"score_cases",compact_video.score_cases):
                runner.score(shard)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--shard",type=int,choices=range(7))
    cli.add_argument("--pair",action="store_true")
    args = cli.parse_args()
    pair() if args.pair else execute(args.shard)
