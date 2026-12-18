"""Paired direct development cases for the fixed gripper command filter."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, SHARED, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer as renderer
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v217_visual_proprio_reliability import probe as parent
from v220_gripper_chunk_filter import filter as rule, policy as old_filter
from v224_pose_surface_prior import development as runner
from v224_pose_surface_prior.paired_progress import ANCHOR, IDENTITY, read
from v237_grip_relative_surface import production as grip


BASE = Path(__file__).resolve().parent
OUT = BASE / "development"
PLAN = OUT / "plan.json"
ARM = "gripper_chunk_filter"
ASSETS = SHARED / "assets/cosmos_visual_alignment" / BASE.name / "evaluation"
UPPER = ROOT / "alignment/reports/gripper_filter_full_trial_upper_bound_20261121.json"
CHECK = ROOT / "alignment/v220_gripper_chunk_filter/archived_action_screen.json"


class Policy(old_filter.Policy):
    def action(self, current, seed):
        before = self.calls
        if before == 0:
            self.previous_gripper = None
        raw = []
        original = self.runtime.predict_action

        def observe_action(*args, **kwargs):
            result = original(*args, **kwargs)
            raw.append(result.copy())
            return result

        with patch.object(self.runtime, "predict_action", observe_action):
            filtered = super().action(current, seed)
        assert len(raw) == 1 and np.array_equal(raw[0][:, :6], filtered[:, :6])
        changed = np.flatnonzero(raw[0][:, 6] != filtered[:, 6]).tolist()
        if self.dest is not None and not getattr(self, "ipc_preflight_active", False):
            row = dict(chunk=before, changed=changed, original_sha256=sha256(raw[0].tobytes()).hexdigest(),
                       planned_sha256=sha256(filtered.tobytes()).hexdigest())
            with (self.dest / "gripper_filter_trace.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
        return filtered


def capacity():
    prior = grip.capacity()
    extra = sum(max(0, limit - used_bytes(grip.ASSETS / name)) for name,limit in
                (("training", TRAIN_BYTES), ("evaluation", EVAL_BYTES)))
    own = max(0, EVAL_BYTES - used_bytes(ASSETS))
    projected = prior["projected_bytes"] + extra + own
    return dict(prior=prior, grip_remaining_bytes=extra, new_evaluation_reserve=own, forecast=projected,
                admitted=prior["admitted"] and projected <= prior["limit"], cap=prior["limit"])


def self_test():
    from types import SimpleNamespace
    import torch

    command = np.arange(56, dtype=np.float64).reshape(8, 7)
    command[:, 6] = [0, 0, 1, 1, 0, 0, 0, 0]
    runtime = SimpleNamespace(mode="cpu_fixture", predict_action=lambda current, seed: command.copy())
    policy = Policy(runtime, ARM)
    policy.ipc_preflight_active = True
    with patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "manual_seed_all"):
        assert policy.reset()["gripper_filter_history_cleared"]
        before = policy.action(None, 7)
        policy.calls, policy.previous_gripper = 0, 1
        after = policy.action(None, 7)
        assert np.array_equal(before, after)
        assert np.array_equal(after[:, :6], command[:, :6]) and np.count_nonzero(after[:, 6]) == 0
        assert policy.reset()["gripper_filter_history_cleared"] and policy.previous_gripper is None


def commit_plan():
    path = BASE / "submission.json"
    submission = read(path)
    assert submission["job"] == os.environ["SLURM_JOB_ID"] and all(sha(f) == h for f,h in submission["sources"].items())
    proof = read(CHECK)
    assert proof["training_updates"] == proof["scored_rollouts"] == 0
    assert proof["clean_demo_stats"]["validation"]["changed_steps"] == 0
    assert proof["length"] == rule.MAX_PULSE == 3 and proof["chunk"] == rule.CHUNK == 8
    self_test()
    anchor = parent.checked()
    point = anchor["checkpoint"]
    assert point["step"] == 10000 and point["full_restore_exact"]
    manifest, protocol = reference.checked()
    old = read(ANCHOR)
    assert old["complete_protocol"] and old["protocol"] == protocol["identity_sha256"]
    assert point["receipt"]["sha256"] == old["checkpoints"]["candidate"]
    assert [r["case_id"] for r in old["rows"]] == manifest["case_ids"]
    upper = read(UPPER)
    assert upper["new_rollouts"] == upper["training_updates"] == 0
    assert [r["case"] for r in upper["rows"]] == manifest["case_ids"]
    with storage_snapshot_lock():
        room = capacity()
        write(OUT / "capacity.json", dict(utc=now(), **room))
        assert room["admitted"]
        paths = [path, CHECK, UPPER, parent.PLAN, ANCHOR, reference.MANIFEST, renderer.CONTRACT]
        plan = dict(utc=now(), point=point, cases=manifest["case_ids"], protocol=protocol["identity_sha256"],
                    clean_fixture=manifest["fixtures"]["clean_t00_i07"],
                    renderer=renderer.checked(renderer.CONTRACT)["identity_sha256"],
                    unchanged_native_checkpoint=True, original_clean_only=True, control_updates=0,
                    rule="prespecified v220, returns within the planned eight actions and pulse at most three",
                    sources={**submission["sources"], **{str(f): sha(f) for f in paths}})
        plan["identity_sha256"] = digest(plan)
        write(PLAN, plan)
    return True


def streams(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def summarize(plan):
    from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
    from v94_parallel_predictive_evaluation.result_audit.audit import paired

    old = read(ANCHOR)
    references = [dict(r, arm="v184_base", success=r["candidate"]) for r in old["rows"]]
    cases = []
    sources = {str(ANCHOR): sha(ANCHOR)}
    for shard in range(7):
        file = OUT / f"verified_shard{shard}.json"
        receipt = read(file)
        assert receipt["eval_plan_sha256"] == plan["identity_sha256"] and observe(receipt["job"]) == ("COMPLETED", "0:0")
        assert len(receipt["rows"]) == 20
        sources[str(file)] = sha(file)
        for record in receipt["rows"]:
            root = Path(record["metadata"]).parent
            traces, control = (streams(root / name) for name in ("gripper_filter_trace.jsonl", "action_trace.jsonl"))
            assert len(traces) == len(control) == (record["steps"]+7)//8
            for i, (t, a) in enumerate(zip(traces, control, strict=True)):
                assert i == t["chunk"] == a["chunk"] and t["planned_sha256"] == a["action_sha256"]
                assert bool(t["changed"]) == (t["original_sha256"] != t["planned_sha256"])
            changed = [t["chunk"] for t in traces if t["changed"]]
            executed = sum(t["chunk"]*8 + step < record["steps"] for t in traces for step in t["changed"])
            cases.append(dict(record, changed_planned_chunks=len(changed), first_changed_chunk=changed[0] if changed else None,
                              executed_gripper_edits=executed))
    for known, actual in zip(references, cases, strict=True):
        assert all(known[k] == actual[k] for k in IDENTITY)
        if not actual["executed_gripper_edits"]:
            original_actions = Path(known["candidate_video"]).with_name("actions.npy")
            new_actions = Path(actual["metadata"]).with_name("actions.npy")
            actual["original_commands_exact_when_no_executed_edits"] = sha(original_actions) == sha(new_actions)
    metrics = {}
    for cat in ("Clean", "OOD", "Light Conditions", "Background Textures", "Sensor Noise"):
        subset = [r for r in (*references, *cases) if r["category"] == cat or (cat == "OOD" and r["suite"] == "plus")]
        metrics[cat] = dict(**paired(subset,"v184_base",ARM), task_cluster_95pp=cluster_interval(subset,"v184_base",ARM),
                            successes={a:sum(r["success"] for r in subset if r["arm"] == a) for a in ("v184_base", ARM)})
    write(OUT / "paired_v184.json", dict(utc=now(), protocol=plan["protocol"], metrics=metrics, reference=references,
                                         candidate=cases, new_training_updates=0, source_sha256=sources))


def run(shard):
    with patch.multiple(runner, BASE=BASE, OUT=OUT, PLAN=PLAN, ASSETS=ASSETS, ARM=ARM, Policy=Policy,
                        commit_plan=commit_plan, summarize=summarize):
        runner.execute(shard)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(7))
    run(parser.parse_args().shard)
