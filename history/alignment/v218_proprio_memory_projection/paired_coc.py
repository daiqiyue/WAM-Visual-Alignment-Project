"""Same-node direct control comparisons under a distinct COC evaluation protocol."""

from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
import multiprocessing as mp
import os
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from v3.evaluate import run_trial
from v7.evaluate import Policy as NativePolicy
from v33.common import ROOT, digest, now, sha, write
from v33.evaluate import array_hash
from v67_arps.utils import fingerprint
from v80_native7500_evaluation.evaluate import validate_result
from v92_checkpoint_io.checkpoint import load
from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer
from v121_adapter_interpolation import evaluation
from v124_future_noise_medoid import screen as runtime_source
from v125_plus_glass_replay.production_renderer import CONTRACT, checked as renderer_checked
from v154_wrist_metric_correspondence.compact_video import render_compact
from v166_clean_object_motion_readout.probe import read, slurm_done
from v217_visual_proprio_reliability import probe
from v220_gripper_chunk_filter.filter import filter_chunk

from . import project
from .screen import allocation


BASE = Path(__file__).resolve().parent
ARCHIVE = ROOT / "alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json"
PLAN = BASE / "paired_coc_plan.json"
ARMS = ("native", "gripper_filter", "visual_projection")
MAX_REFERENCE_STATE_DELTA = 1e-10


def freeze():
    assert not PLAN.exists()
    prior, protocol = evaluation.checked()
    anchor = read(ARCHIVE)
    earlier = (BASE / "submission_job.txt").read_text().strip()
    slurm_done(earlier)
    fit = BASE / f"GPU_{earlier}" / "completed.json"
    assert read(fit)["eligible_for_direct_plus"]
    screen_plan = read(fit.with_name("plan.json"))
    decoder = screen_plan["fit_path"]
    assert sha(decoder) == screen_plan["sources"][decoder]
    assert anchor["complete_protocol"] and anchor["protocol"] == protocol["identity_sha256"]
    assert prior["case_ids"] == [r["case_id"] for r in anchor["rows"]]
    categories = ("Light Conditions", "Background Textures", "Sensor Noise")
    smoke = ["clean_t00_i07", "clean_t05_i07"]
    smoke += [next(r["case_id"] for r in protocol["cases"] if r["category"] == name) for name in categories]
    numerical_states = {r["case_id"]: str(Path(r["candidate_video"]).with_name("initial_sim_state.npy")) for r in anchor["rows"]}
    sources = (Path(__file__), BASE/"PAIRED_COC_GPU.sbatch", Path(project.__file__), probe.PLAN, fit, Path(decoder),
               ARCHIVE, CONTRACT, evaluation.MANIFEST, ROOT/"alignment/v220_gripper_chunk_filter/filter.py")
    plan = dict(utc=now(),arm_order=list(ARMS),historical_protocol=protocol["identity_sha256"],
                both_cameras_and_proprio_exact_to_archive=True,max_reference_state_delta=MAX_REFERENCE_STATE_DELTA,
                current_start_exact_between_arms=True,checkpoint=anchor["checkpoints"]["candidate"],
                prior_action_screen=earlier,fit_path=decoder,smoke_cases=smoke,full_cases=prior["case_ids"],
                archived_initial_states={key:{"path":f,"sha256":sha(f)} for key,f in numerical_states.items()},
                sources={str(p):sha(p) for p in sources},shared_writes=0,new_training_updates=0)
    plan["identity_sha256"] = digest(plan)
    write(PLAN,plan)
    print("LOCKED_PAIRED_COC",plan["identity_sha256"],smoke,flush=True)


class Policy(NativePolicy):
    def __init__(self, runtime, arm, case, reference, common, reader=None):
        super().__init__(runtime)
        self.arm, self.case, self.reference, self.common = arm, case, reference, common
        self.reader = reader

    def reset(self):
        self.previous = None
        self.edited = 0
        self.projected_blocks = 0
        return {**super().reset(),"gripper_history_cleared":True}

    def action(self, current, seed):
        if self.calls == 0:
            state = np.load(self.dest/"initial_sim_state.npy",allow_pickle=False)
            physical = np.asarray(self.reference, dtype=np.float64)
            assert state.shape == physical.shape and np.isfinite(state).all()
            residual = float(np.abs(state - physical).max())
            actual = dict(image_sha256=array_hash(current.image),wrist_sha256=array_hash(current.wrist_image),
                          proprio_sha256=array_hash(current.proprio),instruction=current.instruction,
                          post_warmup_simulator_state_sha256=array_hash(state))
            historical = read(self.case["canonical_start_reference"])
            inputs = {k:actual[k]==v for k,v in historical.items() if k!="post_warmup_simulator_state_sha256"}
            peer = self.common.get(self.case["case_id"],actual)
            checked = all(inputs.values()) and residual <= MAX_REFERENCE_STATE_DELTA and actual == peer
            write(self.dest/"canonical_start_guard.json",dict(passed=checked,historical_input_fields_exact=inputs,
                  numerical_residual=residual,actual=actual,paired_actual=peer,distinct_coc_protocol=True))
            assert checked, (self.case["case_id"],self.arm,inputs,residual,actual==peer)
            self.common.setdefault(self.case["case_id"],actual)
        actions = super().action(current,seed)
        if self.reader is not None:
            self.projected_blocks += int(self.reader.last["executed"])
        if self.arm == "gripper_filter":
            fixed = filter_chunk(actions,self.previous)
            self.previous = fixed[-1,6]
            self.edited += int(np.count_nonzero(fixed[:,6]!=actions[:,6]))
            return fixed
        return actions


def run(shard):
    gpu = allocation(torch)
    assert gpu["model"] == "NVIDIA L40S"
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"PAIRED_{job}"
    out.mkdir()
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    assert all(sha(p)==h for p,h in plan["sources"].items())
    assert plan["max_reference_state_delta"] == MAX_REFERENCE_STATE_DELTA
    _, protocol = evaluation.checked()
    assert protocol["identity_sha256"] == plan["historical_protocol"]
    renderer = renderer_checked(CONTRACT)
    selected = plan["smoke_cases"] if shard is None else plan["full_cases"][20*shard:20*(shard+1)]
    if shard is not None:
        smoke = (BASE/"paired_coc_smoke_job.txt").read_text().strip()
        slurm_done(smoke)
        proof = read(BASE/f"PAIRED_{smoke}"/"completed.json")
        assert proof["plan"]==plan["identity_sha256"] and len(proof["rows"])==len(plan["smoke_cases"])*len(ARMS)
        assert {row["case"] for row in proof["rows"]} == set(plan["smoke_cases"])
        selected = [cid for cid in selected if cid not in plan["smoke_cases"]]
    cases = {c["case_id"]: c for c in protocol["cases"]}
    prior = probe.checked()
    point = prior["checkpoint"]
    assert point["receipt"]["sha256"] == plan["checkpoint"] and point["step"] == 10000
    runtime = runtime_source.restore(out/"runtime",runtime_source.checked())
    assert load(point["receipt"],runtime,read(prior["anchor_plan"]))["step"] == 10000
    assert fingerprint(runtime.model) == point["fingerprint"] and runtime.teacher is None
    runtime.model.eval().requires_grad_(False)
    projector = project.load(plan["fit_path"],"cuda")
    comparison = dict(job=job,plan=plan["identity_sha256"],device=gpu,renderer=renderer["identity_sha256"],
                      distinct_same_node_protocol=True,archive_scores_used=False,rows=[],training_updates=0,shared_writes=0)
    common = {}
    context = mp.get_context("spawn")
    for suite in dict.fromkeys(cases[cid]["suite"] for cid in selected):
        parent, child = context.Pipe()
        worker = context.Process(target=render_compact,args=(child,suite,str(out/f"renderer_{suite}"),runtime.mode,str(CONTRACT)))
        worker.start()
        child.close()
        try:
            for cid in (cid for cid in selected if cases[cid]["suite"]==suite):
                case = cases[cid]
                start = plan["archived_initial_states"][cid]
                assert sha(start["path"]) == start["sha256"]
                physical = np.load(start["path"],allow_pickle=False)
                for arm in ARMS:
                    model = dict(arm=arm,sha256=point["receipt"]["sha256"],step=10000)
                    dest = out/"cases"/cid/arm
                    dest.mkdir(parents=True)
                    reader = project.Readout(runtime,projector) if arm=="visual_projection" else None
                    actor = Policy(runtime,arm,case,physical,common,reader)
                    guard = patch.object(runtime,"memories",reader) if reader is not None else nullcontext()
                    with TemporaryDirectory(prefix="coc_paired_trial_") as temp:
                        local = Path(temp)
                        actor.dest = local
                        write(local/"trial_contract.json",dict(arm=arm,case_id=cid,spec=case["spec"],
                              checkpoint_sha256=model["sha256"],protocol_sha256=plan["identity_sha256"]))
                        try:
                            with guard:
                                result = run_trial(actor,worker,parent,case["spec"],local)
                            validate_result(local,result,case,model,plan)
                        finally:
                            for name in ("canonical_start_guard.json","first_input.json","initial_sim_state.npy",
                                         "raw_initial_state_guard.json","reset.json","action_trace.jsonl","actions.npy",
                                         "metadata.json","trial_contract.json"):
                                if (local/name).exists():
                                    shutil.copyfile(local/name,dest/name)
                    row = dict(case=cid,arm=arm,category=case["category"],suite=suite,success=result["success"],
                               steps=result["steps"],gripper_commands_changed=actor.edited,projected_blocks=actor.projected_blocks,
                               state=common[cid],metadata_sha256=sha(dest/"metadata.json"),
                               actions_sha256=sha(dest/"actions.npy"),path=str(dest))
                    comparison["rows"].append(row)
                    write(out/"progress.json",comparison)
                    print("DIRECT_PAIRED",cid,arm,result["success"],result["steps"],flush=True)
        finally:
            stop_renderer(worker,parent)
        assert worker.exitcode == 0
    assert fingerprint(runtime.model) == point["fingerprint"]
    assert len(comparison["rows"]) == len(selected)*len(ARMS)
    write(out/"completed.json",comparison)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--freeze",action="store_true")
    cli.add_argument("--shard",type=int,choices=range(7))
    args = cli.parse_args()
    freeze() if args.freeze else run(args.shard)
