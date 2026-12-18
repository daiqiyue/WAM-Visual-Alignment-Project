"""Score either 15k endpoint with the existing locked direct simulator protocol."""

from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer as renderer
from v133_new_visual_motion import development as runner
from v154_wrist_metric_correspondence import compact_video
from v173_full_motion_alignment.development import scoped_budget

from .production import ARMS, ASSETS, BASE, EVAL_BYTES, LAST, OUT as TRAIN, checked, endpoints, read, room, trial


LABELS = dict(matched_native="contact_native_15k",bilateral_contact="contact_heatmap_15k")


def freeze(arm,out):
    source = endpoints()[arm]
    receipt = read(source)
    plan = checked()
    manifest, protocol = reference.checked()
    assert receipt["plan"]==plan["identity_sha256"] and receipt["original_clean_only"]
    assert receipt["no_teacher_in_policy"] and receipt["new_rollouts"]==0
    assert receipt["new_updates"]==trial.FULL and receipt["prefix_reproduced"]==trial.SHORT
    assert receipt["coverage"]["split"]=="train" and receipt["coverage"]["unique_episodes"]==308
    trace = source.with_name("updates.jsonl")
    assert sha(trace)==receipt["updates_sha256"]
    with trace.open() as f:
        for raw,spec in zip(f,plan["schedule"],strict=True):
            row = json.loads(raw)
            assert row["step"]==spec["index"]+1 and row["key"]==spec["reference"]["key"]
            assert (row["auxiliary"] is None)==(spec["label"] is None)
    point = receipt["point"]
    assert point["step"]==LAST and point["full_restore_exact"]
    assert point["receipt"]["exact_training_resume_available"] and sha(point["receipt"]["path"])==point["receipt"]["sha256"]
    assert sha(point["validation"])==point["validation_sha256"]
    assert plan["cases"]==manifest["case_ids"] and plan["protocol"]==protocol["identity_sha256"]
    files = (Path(__file__),BASE/"DEVELOPMENT_GPU.sbatch",source,renderer.CONTRACT,reference.MANIFEST,
             ROOT/"alignment/cosmos_eval_shard.py")
    record = dict(utc=now(),cases=plan["cases"],protocol=plan["protocol"],training_plan=plan["identity_sha256"],point=point,
                  control_10k=plan["control_10k"],clean_fixture=manifest["fixtures"]["clean_t00_i07"],
                  renderer=renderer.checked(renderer.CONTRACT)["identity_sha256"],sources={str(f):sha(f) for f in files})
    record["identity_sha256"] = digest(record)
    write(out/"plan.json",record)


def execute(arm,shard):
    label = LABELS[arm]
    out = BASE/"development"/arm
    path = out/"plan.json"
    if shard is None:
        out.mkdir(exist_ok=True,parents=True)
        if not path.exists():
            with storage_snapshot_lock():
                budget = room()
                write(out/"capacity_at_evaluation.json",budget)
                if not budget["admitted"]:
                    write(out/"not_run_capacity.json",dict(utc=now(),reason="shared_project_limit",projected=budget["projected_bytes"]))
                    raise SystemExit("Direct evaluation did not pass the team capacity check")
            freeze(arm,out)

    def worker(args):
        assert args[-2]==str(BASE/"DEVELOPMENT_GPU.sbatch")
        return submit([*args,arm])

    def tag(path,value):
        if Path(path).name.startswith("verified_shard"):
            for row in value["rows"]:
                assert row["arm"]==label
                row["source"]="v216 fixed direct clean and exposed LIBERO-Plus development"
        write(path,value)

    with patch.multiple(runner,BASE=BASE,OUT=out,PLAN=path,ARM=label,ASSET_ROOT=ASSETS/"evaluation"/arm,
                        LAST=LAST,TRAIN=TRAIN,EVAL_BYTES=EVAL_BYTES,fit_plan=checked,
                        NODES=("compute-node",),Budget=scoped_budget,write=tag,submit=worker):
        if shard is None:
            runner.dispatch()
            if read(out/"dispatch.json")["status"]!="both_fixed_endpoints_independently_verified":
                raise SystemExit("Direct evaluation did not reach its independently verified endpoint")
        else:
            with patch.object(renderer,"score_cases",compact_video.score_cases):
                runner.score(shard)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("--shard",type=int,choices=range(7))
    q = p.parse_args()
    execute(q.arm,q.shard)
