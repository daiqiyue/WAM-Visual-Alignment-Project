"""Check the existing renderer contract on L40S using archived commands only."""

import multiprocessing
import os
from pathlib import Path
import traceback

import torch

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.reset_probe import run as clean_reset
from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer
from v121_adapter_interpolation import evaluation
from v125_plus_glass_replay import production_renderer as renderer
from v125_plus_glass_replay.production_renderer_probe import replay
from v125_plus_glass_replay.replay_gpu import checked as check_eight
from v125_plus_glass_replay.severity1_ipc import checked as check_one
from v166_clean_object_motion_readout.probe import read, slurm_done

from .screen import allocation


BASE = Path(__file__).resolve().parent


def run():
    gpu = allocation(torch)
    assert gpu["model"] == "NVIDIA L40S"
    torch.set_num_threads(8)
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"RENDERER_{job}"
    out.mkdir()
    prior_job = (BASE / "submission_job.txt").read_text().strip()
    slurm_done(prior_job)
    previous = BASE / f"GPU_{prior_job}" / "completed.json"
    assert read(previous)["eligible_for_direct_plus"] and read(previous)["shared_writes"] == 0
    _, protocol = evaluation.checked()
    contract = renderer.checked(renderer.CONTRACT)
    one, eight = check_one(), check_eight()
    reference = one["archived_result"]
    archive = (("severity8",eight,eight["existing_actions"],read(eight["existing_result"])),
               ("severity1",one,Path(reference["metadata"]).parent/"actions.npy",reference))
    evidence = dict(utc=now(),job=job,device=gpu,protocol=protocol["identity_sha256"],
                    renderer=contract["identity_sha256"],inputs={str(p):sha(p) for p in
                    (Path(__file__),BASE/"QUALIFY_COC_RENDERER.sbatch",previous,renderer.CONTRACT)},
                    clean={},plus={},new_scored_rollouts=0,new_policy_actions=0,shared_writes=0,training_updates=0)
    try:
        reset = clean_reset(out/"clean_reset",protocol)
        evidence["clean"] = dict(passed=reset["all_four_exact"],path=str(out/"clean_reset"/"completed.json"))
    except Exception:
        evidence["clean"] = dict(passed=False,error=traceback.format_exc())
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    worker = context.Process(target=renderer.render_server,args=(child,"plus",str(out/"renderer"),
                                                                 "exact_production_renderer",str(renderer.CONTRACT)))
    worker.start()
    child.close()
    try:
        for name, plan, actions, expected in archive:
            try:
                found = replay(out,worker,parent,plan,actions,expected)
                evidence["plus"][name] = dict(passed=True,actual=found,archived_actions_sha256=sha(actions))
            except Exception:
                evidence["plus"][name] = dict(passed=False,error=traceback.format_exc())
            write(out/"progress.json",evidence)
    finally:
        stop_renderer(worker,parent)
    evidence["renderer_worker_exit"] = worker.exitcode
    evidence["exact_compatibility"] = (worker.exitcode == 0 and evidence["clean"]["passed"]
                                       and all(evidence["plus"][k]["passed"] for k, *_ in archive))
    write(out/"qualification.json",evidence)
    assert evidence["exact_compatibility"], out/"qualification.json"


if __name__ == "__main__":
    run()
