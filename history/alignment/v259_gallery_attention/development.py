"""Deploy the qualified clean exemplar score through the locked native policy."""

from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, SHARED, digest, now, sha, write
from v110_key_selected_evaluation import policy as locked
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer as renderer
from v154_wrist_metric_correspondence.storage import EVAL_BYTES
from v166_clean_object_motion_readout.probe import slurm_done
from v224_pose_surface_prior import development as common
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as encoder
from v253_dino_wrist_action_bias.bias import offsets, wrist_bias
from v256_completed_geometry_capacity import resume
from . import probe


BASE = probe.BASE
OUT = BASE / "development"
PLAN = OUT / "plan.json"
ASSETS = SHARED / "assets/cosmos_visual_alignment" / BASE.name / "evaluation"
ARM = "gallery_wrist_attention"
SPLIT = ROOT / "dataset_split_v3.json"


def instruction_key(instruction):
    return " ".join(instruction.lower().split())


def instruction_index():
    by_instruction = {}
    for row in read(SPLIT)["episodes"]:
        if row["split"] == "train":
            key = instruction_key(row["instruction"])
            assert by_instruction.setdefault(key, row["task_index"]) == row["task_index"]
    assert len(by_instruction) == 10 and set(by_instruction.values()) == set(range(10))
    return by_instruction


class Policy(locked.Policy):
    def __init__(self, runtime, arm):
        import torch
        from transformers import Dinov2WithRegistersModel

        super().__init__(runtime, arm)
        p = probe.checked()
        saved = read(PLAN)
        assert p["source_checkpoint"]["receipt"]["sha256"] == saved["point"]["receipt"]["sha256"]
        _, self.states, self.templates, self.episodes = probe.training_gallery()
        self.coverage = p["gallery_episode_coverage"]
        self.by_instruction = instruction_index()
        self.scale = p["training_scale"]
        self.project = torch.randn(768, 64, generator=torch.Generator().manual_seed(24601)).cuda() / 8
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            teacher, info = Dinov2WithRegistersModel.from_pretrained(str(encoder.DINO), local_files_only=True, output_loading_info=True)
        assert all(not info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
        self.teacher = teacher.eval().requires_grad_(False).cuda()

    def action(self, current, seed):
        import torch

        if getattr(self, "ipc_preflight_active", False):
            return super().action(current, seed)
        task = self.by_instruction[instruction_key(current.instruction)]
        previous = self.calls
        selected, usage, span = [], [], 0.
        if self.coverage[str(task)]:
            state = np.r_[np.eye(10)[task], current.proprio, (8 * previous) / 520]
            with torch.no_grad():
                tokens = encoder.teacher_grid(self.teacher, current, self.project)[1].cpu().numpy().astype(np.float16).astype(np.float32)
                score, selected = probe.gallery.retrieve(state, tokens, self.states, self.templates, self.episodes)
                mask = offsets(torch.as_tensor(score, device="cuda", dtype=torch.float32), self.scale)
                span = float(mask.max() - mask.min())
                with wrist_bias(self.runtime, mask) as usage:
                    action = super().action(current, seed)
        else:
            action = super().action(current, seed)
        assert self.dest is not None and len(usage) in (0, 32)
        with (self.dest / "workspace_prior_trace.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(chunk=previous, cells=196 if usage else 0, reader_calls=len(usage), offset_span=span,
                                         training_task_index=task, support_count=len(selected))) + "\n")
        return action


def commit_plan():
    p = probe.checked()
    jobs = (BASE / "submission.txt").read_text().splitlines()
    assert len(jobs) == 2
    for job in jobs:
        slurm_done(job)
    verified = BASE / "verified.json"
    result = read(verified)
    receipt = BASE / f"GPU_{jobs[0]}/completed.json"
    assert result["plan"] == p["identity_sha256"] and result["source"] == sha(receipt)
    assert result["clean_screen_passed"] and result["active_windows"] == 126 and result["fallback_windows"] == 16
    manifest, protocol = reference.checked()
    anchor = read(common.ANCHOR)
    point = p["source_checkpoint"]
    assert anchor["complete_protocol"] and anchor["protocol"] == protocol["identity_sha256"]
    assert anchor["checkpoints"]["candidate"] == point["receipt"]["sha256"] and point["full_restore_exact"]
    assert [r["case_id"] for r in anchor["rows"]] == manifest["case_ids"]
    names = instruction_index()
    mapped = {}
    for row in protocol["cases"]:
        if row["case_id"] in manifest["case_ids"]:
            f = Path(row["canonical_start_reference"])
            assert sha(f) == row["canonical_reference_sha256"]
            idx = names[instruction_key(read(f)["instruction"])]
            assert mapped.setdefault(row["task_index"], idx) == idx
    assert set(mapped) == set(mapped.values()) == set(range(10))
    with storage_snapshot_lock():
        cap = resume.capacity(read(resume.PLAN), "target")
        reserved = max(0, EVAL_BYTES - used_bytes(ASSETS))
        forecast = cap["projected_bytes"] + reserved
        admitted = cap["admitted"] and forecast <= cap["limit"]
        write(OUT / "capacity.json", dict(utc=now(), cap=cap["limit"], forecast=forecast, reserved=reserved,
                                           baseline=cap, admitted=admitted))
        if not admitted:
            write(OUT / "not_run.json", dict(utc=now(), reason="measured team storage with concurrent reservations", forecast=forecast))
            return False
        signed = (Path(__file__), BASE / "DEVELOPMENT_CPU.sbatch", BASE / "DEVELOPMENT_GPU.sbatch", probe.PLAN,
                  verified, receipt, common.ANCHOR, reference.MANIFEST, renderer.CONTRACT, SPLIT, resume.PLAN)
        trial = dict(utc=now(), arm=ARM, cases=manifest["case_ids"], protocol=protocol["identity_sha256"], point=point,
                     clean_fixture=manifest["fixtures"]["clean_t00_i07"], renderer=renderer.checked(renderer.CONTRACT)["identity_sha256"],
                     original_clean_only=True, no_privileged_inputs=True, eval_to_training_task_index=mapped,
                     sources={str(f): sha(f) for f in signed})
        trial["identity_sha256"] = digest(trial)
        write(PLAN, trial)
    return True


def execute(shard):
    with patch.multiple(common, BASE=BASE, OUT=OUT, PLAN=PLAN, ASSETS=ASSETS, ARM=ARM,
                        Policy=Policy, commit_plan=commit_plan):
        common.execute(shard)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--shard", type=int, choices=range(7))
    execute(cli.parse_args().shard)
