"""Continue the same native baseline with work-surface consistency at all readers."""

from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct import live_readback as counterpart
from v217_visual_proprio_reliability import probe as reference
from v217_visual_proprio_reliability.static_context_screen import values_to_mean
from v221_surface_consistency import train as single
from v221_surface_consistency.all_reader_probe import all_reader_consistency
from v222_clean_surface_coverage.coverage import BASE as LABELS, read


BASE = Path(__file__).resolve().parent
OUT = BASE / "production"
PLAN = OUT / "plan.json"
ARM = "all_reader_work_surface_consistency"


def freeze():
    assert not PLAN.exists()
    submitted = OUT / "submission.json"
    lock = read(submitted)
    assert lock["training_job"] == os.environ["SLURM_JOB_ID"]
    assert all(sha(path) == value for path, value in lock["sources"].items())
    slurm_done(lock["label_audit"])
    slurm_done(lock["gradient_probe"])
    label_path = LABELS / "verified.json"
    label = read(label_path)
    assert label["identity_sha256"] == digest({k:v for k,v in label.items() if k!="identity_sha256"})
    assert label["original_clean_only"] and label["policy_updates"] == label["shared_writes"] == 0
    assert all(sha(path) == value for path,value in label["source_sha256"].items())
    probe_path = LABELS / f"PROBE_{lock['gradient_probe']}" / "completed.json"
    measured = read(probe_path)
    selection = read(probe_path.with_name("selected.json"))
    assert selection["label"] == label["identity_sha256"]
    assert measured["policy_updates"] == measured["new_rollouts"] == measured["shared_writes"] == 0
    assert [row["example"] for row in measured["gradient"]] == selection["train"]
    assert [row["example"] for row in measured["validation"]] == selection["independent_validation"]
    assert label["new_coverage"]["train"]["tasks"] and label["new_coverage"]["validation"]["tasks"]
    assert all(row["auxiliary"] > 0 for row in measured["gradient"])
    parent = reference.checked()
    assert measured["checkpoint"] == parent["checkpoint"]["receipt"]["sha256"]
    plan_path = counterpart.OUT / "plan.json"
    receipt_path = counterpart.OUT / "submission.json"
    match, arms = read(plan_path), read(receipt_path)
    assert match["identity_sha256"] == arms["plan"] and match["original_clean_only"] and match["native_784"]
    assert parent["checkpoint"]["step"] == single.START
    assert parent["checkpoint"]["receipt"]["sha256"] == match["parent_10k"]
    clean = label["eligible_masks"]["train"]
    validation = label["eligible_masks"]["validation"]
    schedule = single.design(match["schedule"], clean)
    assert len({row["window"]["episode_index"] for row in schedule}) == 308
    calibration = single.round_robin(sorted(clean,key=lambda row:digest([223,row])))[:32]
    held = single.round_robin(sorted(validation,key=lambda row:digest([223,row])))[:64]
    assert len(calibration) == len({row["episode"] for row in calibration}) == 32
    assert not {row["episode"] for row in calibration} & {row["episode"] for row in held}
    paths = [*map(Path,lock["sources"]), submitted, label_path, probe_path, probe_path.with_name("selected.json"),
             plan_path, receipt_path, reference.PLAN]
    result = dict(utc=now(), checkpoint=parent["checkpoint"], anchor_plan=parent["anchor_plan"],
                  matched_plan=match["identity_sha256"], matched_training_array=arms["training"],
                  clean_validation_indices=match["validation_indices"], label_identity=label["identity_sha256"],
                  calibration=calibration, held=held, schedule=schedule, protocol=match["protocol"], cases=match["cases"],
                  original_clean_only=True, new_updates=len(schedule), shared_writes_during_training=0, readers=list(range(8)),
                  sources={str(path):sha(path) for path in paths})
    result["identity_sha256"] = digest(result)
    write(PLAN,result)
    return result


def auxiliary(runtime, memories, item, seed, mask):
    return all_reader_consistency(runtime, memories, item, seed, mask), None, None


@contextmanager
def replace_decoder_values(runtime, mask):
    blocks = runtime.model.action_model.native.model.transformer_blocks
    called = []

    def edit(values, reader):
        called.append(reader)
        return values_to_mean(values, mask)

    with ExitStack() as stack:
        for i in range(8):
            attention = blocks[2*i].attn1
            assert attention.processor.__class__.__name__ == "AttnProcessor2_0" and not attention.norm_cross
            stack.callback(attention.to_v.register_forward_hook(lambda _m,_a,t,j=i:edit(t,j)).remove)
        yield
    assert called == list(range(8))


@contextmanager
def configure_training():
    with patch.multiple(single, BASE=BASE, OUT=OUT, PLAN=PLAN, ARM=ARM, freeze=freeze,
                        surface_consistency=auxiliary, replace_values=replace_decoder_values):
        yield


if __name__ == "__main__":
    with configure_training():
        single.train()
