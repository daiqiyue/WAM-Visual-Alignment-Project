"""Run the same native checkpoint with four executed commands before observing again."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import tarfile
import time
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v121_adapter_interpolation import evaluation as original
from v125_plus_glass_replay import production_renderer as renderer
from v154_wrist_metric_correspondence.compact_video import write_video
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read

from . import probe


BASE = probe.BASE
PLAN = BASE / "closed_loop_plan.json"
OUT = BASE / "closed_loop"
ARM = "native_refresh4"
PREFIX = 4
ANCHOR = ROOT / "alignment/v184_query_free_wrist_policy/development/summary.json"


def policy_seed(chunk):
    return 7 + chunk//2


def action_bytes(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def executed_prefixes(chunks, steps):
    planned = np.asarray(chunks)
    assert planned.ndim == 3 and planned.shape[1:] == (8,7) and np.isfinite(planned).all()
    assert len(planned) == (steps+PREFIX-1)//PREFIX and 0 < steps <= 520
    out = planned[:, :PREFIX].reshape(-1,7)[:steps].copy()
    out[:,6] = np.where(out[:,6] < .5,1,-1)
    return out


def freeze():
    assert not PLAN.exists()
    p = probe.checked()
    manifest, protocol = original.checked()
    cases = protocol["cases"]
    keys = [r["case_id"] for r in cases]
    assert len(keys) == len(set(keys)) == 140 and keys == manifest["case_ids"]
    anchor = {r["case_id"]:r for r in read(ANCHOR)["rows"] if r["arm"] == "query_free_wrist_alignment"}
    checkpoint = p["checkpoint"]["receipt"]["sha256"]
    assert set(anchor) == set(keys)
    assert all(r["checkpoint_sha256"] == checkpoint and r["protocol_sha256"] == protocol["identity_sha256"] for r in anchor.values())
    traces = {case:Path(anchor[case]["metadata"]).with_name("action_trace.jsonl") for case in keys}
    first = {}
    for case,path in traces.items():
        with path.open() as f:
            row = json.loads(next(f))
        assert row["chunk"] == 0 and row["video_seed"] == 7 and row["shape"] == [8,7]
        first[case] = row["action_sha256"]
    categories = sorted({r["category"] for r in cases})
    videos = [min(r["case_id"] for r in cases if r["category"] == c) for c in categories]
    sample = np.arange(2*8*7,dtype=np.float32).reshape(2,8,7)
    expected = np.vstack((sample[0,:4],sample[1,:2]));expected[:,6] = -1
    np.testing.assert_array_equal(executed_prefixes(sample,6),expected)
    assert [policy_seed(i) for i in range(6)] == [7,7,8,8,9,9]
    files = (Path(__file__),BASE/"CLOSED_GPU.sbatch",BASE/"CLOSED_AUDIT_CPU.sbatch",probe.PLAN,ANCHOR,
             original.MANIFEST,renderer.CONTRACT,ROOT/"alignment/scripts/evaluate_plus.py",ROOT/"alignment/v33/evaluate.py",
             ROOT/"phase1/scripts/run_diagnostic.py",ROOT/"alignment/v110_key_selected_evaluation/policy.py",*traces.values())
    x = dict(utc=now(),clean_only_policy=True,updates=0,no_plus_fit=True,checkpoint=p["checkpoint"],
             checkpoint_plan=p["checkpoint_plan"],protocol_sha256=protocol["identity_sha256"],cases=keys,
             first_block_hash=first,video_cases=videos,native_plan_steps=8,executed_prefix=PREFIX,
             seed="7+floor(executed_step/8) with native action seed offset +1",maximum_steps=520,
             note="Observation refresh alone at each midpoint keeps the same seed at the original block boundaries.",
             sources={str(f):sha(f) for f in files})
    x["identity_sha256"] = digest(x)
    write(PLAN,x)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert p["clean_only_policy"] and p["no_plus_fit"] and p["executed_prefix"] == PREFIX
    assert all(sha(f)==h for f,h in p["sources"].items())
    m, protocol = original.checked()
    assert p["protocol_sha256"] == protocol["identity_sha256"] and p["cases"] == m["case_ids"]
    return p, protocol


def render(pipe, suite, root, name, videos):
    from v33 import evaluate
    import run_diagnostic

    class PrefixProxy(evaluate.Proxy):
        def __init__(self, *args):
            super().__init__(*args)
            self.replan_steps = PREFIX

    def selected_video(path, frames, fps):
        if Path(path).parent.name in videos:
            write_video(path,frames,fps)

    evaluate.Proxy = PrefixProxy
    run_diagnostic.mp4 = selected_video
    if suite == "plus":
        import evaluate_plus

        # The old Plus loop hardcodes 8. Use its exact local source except for the period.
        src = inspect.getsource(evaluate_plus.run)
        assert src.count("step%8") == 2
        scope = dict(vars(evaluate_plus),mp4=selected_video)
        exec(compile(src.replace("step%8","step%policy.replan_steps"), __file__, "exec"),scope)
        evaluate_plus.run = scope["run"]
    renderer.render_server(pipe,suite,root,name,str(renderer.CONTRACT))


def trial(policy, worker, pipe, case, path, p):
    path.mkdir()
    policy.dest,policy.case_id = path,case["case_id"]
    reset = policy.reset()
    assert policy.calls == 0 and reset["RNG_seed"] == 7
    write(path/"reset.json",reset)
    pipe.send(("trial",case["spec"],str(path)))
    last = time.monotonic()
    planned, trace = [], []
    while worker.is_alive() or pipe.poll():
        if not pipe.poll(.25):
            if time.monotonic()-last > 180:
                raise TimeoutError("No rendering/command progress in 180 seconds")
            continue
        kind,*data = pipe.recv()
        if kind == "error":
            raise RuntimeError(data[0])
        if kind == "result":
            meta = data[0]
            break
        assert kind == "action" and data[1] == 7
        idx = len(planned)
        assert idx == policy.calls
        value = policy.action(*data)
        assert value.shape == (8,7) and np.isfinite(value).all()
        digest8 = action_bytes(value)
        if idx == 0:
            assert digest8 == p["first_block_hash"][case["case_id"]]
        planned.append(value.copy())
        trace.append(dict(chunk=idx,executed_step=PREFIX*idx,video_seed=policy_seed(idx),action_seed=policy_seed(idx)+1,
                          planned_actions=8,executed_limit=PREFIX,action_sha256=digest8))
        pipe.send(("actions",value))
        last = time.monotonic()
    else:
        raise RuntimeError("Renderer exited without a score")
    assert meta["status"] == "completed" and not meta["exceptions"]
    commands = np.load(path/"actions.npy",allow_pickle=False)
    np.testing.assert_array_equal(commands,executed_prefixes(planned,meta["steps"]))
    np.save(path/"planned_chunks.npy",np.asarray(planned),allow_pickle=False)
    write(path/"action_trace.json",trace)
    write(path/"policy_timing.json",dict(seconds=policy.latencies[-len(planned):]))
    write(path/"metadata.json",dict(meta,workspace_eval_sha256=p["identity_sha256"],case_id=case["case_id"],
                                    checkpoint_sha256=p["checkpoint"]["receipt"]["sha256"],replan_steps=PREFIX))
    return bool(meta["success"]),meta["steps"]


def score(shard):
    import torch
    from isolated_render import test_ipc_equivalence
    from v34.evaluate_repair import install
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v110_key_selected_evaluation.policy import Policy
    from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer
    from v124_future_noise_medoid import screen

    p, protocol = checked()
    node = allocation()
    job = os.environ["SLURM_JOB_ID"]
    path = OUT / f"shard{shard}"
    path.mkdir(parents=True)
    status = dict(utc=now(),job=job,node=node["NodeList"],plan=p["identity_sha256"],results=[],status="running")
    write(path/"status.json",status)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    rt = screen.restore(path/"runtime",screen.checked())
    cp = p["checkpoint"]
    assert load(cp["receipt"],rt,read(p["checkpoint_plan"]))["step"] == 10000
    assert fingerprint(rt.model) == cp["fingerprint"] and rt.teacher is None
    rt.model.eval()
    policy = Policy(rt,ARM)
    install()
    from isolated_render import test_ipc_equivalence as repaired_ipc

    assert test_ipc_equivalence is not repaired_ipc
    (path/"IPC").mkdir()
    status["IPC"] = repaired_ipc(policy,path/"IPC")
    native_predict = rt.predict_action
    rt.predict_action = lambda observation,seed:native_predict(observation,policy_seed(seed-7))
    cases = original.cases_for_shard(protocol,shard)
    assert len(cases) == 20 and len({c["suite"] for c in cases}) == 1
    ctx = multiprocessing.get_context("spawn")
    parent,child = ctx.Pipe()
    worker = ctx.Process(target=partial(render,videos=p["video_cases"]),args=(child,cases[0]["suite"],str(path/"renderer"),rt.mode))
    worker.start()
    child.close()
    try:
        for case in cases:
            success,steps = trial(policy,worker,parent,case,path/case["case_id"],p)
            status["results"].append(dict(case_id=case["case_id"],steps=steps,success=success))
            write(path/"status.json",status)
            print("REFRESH_SCORED",case["case_id"],success,steps,flush=True)
    finally:
        stop_renderer(worker,parent)
    assert fingerprint(rt.model) == cp["fingerprint"]
    status["status"] = "completed"
    write(path/"completed.json",status)


def audit(job_clean,job_plus):
    p, protocol = checked()
    paired = {r["case_id"]:r for r in read(ANCHOR)["rows"] if r["arm"] == "query_free_wrist_alignment"}
    slurm_done(job_clean)
    results = []
    for shard in range(7):
        if shard:
            slurm_done(f"{job_plus}_{shard}")
        path = OUT / f"shard{shard}"
        done = read(path/"completed.json")
        assert done["status"]=="completed" and done["plan"]==p["identity_sha256"]
        for case,item in zip(original.cases_for_shard(protocol,shard),done["results"],strict=True):
            uid = case["case_id"]
            assert uid == item["case_id"]
            q = paired[uid]
            d = path/uid
            m = read(d/"metadata.json")
            trace = read(d/"action_trace.json")
            plans = np.load(d/"planned_chunks.npy",allow_pickle=False)
            actual = np.load(d/"actions.npy",allow_pickle=False)
            np.testing.assert_array_equal(actual,executed_prefixes(plans,m["steps"]))
            assert len(trace)==len(plans) and trace[0]["action_sha256"]==p["first_block_hash"][uid]
            assert all(t["action_sha256"]==action_bytes(z) and t["video_seed"]==policy_seed(i)
                       and t["action_seed"]==policy_seed(i)+1 and t["executed_step"]==i*PREFIX
                       for i,(t,z) in enumerate(zip(trace,plans,strict=True)))
            assert read(d/"canonical_start_guard.json")["passed"] and read(d/"raw_initial_state_guard.json")["passed"]
            assert m["status"]=="completed" and m["replan_steps"]==4 and m["case_id"]==uid
            assert m["workspace_eval_sha256"]==p["identity_sha256"] and not m["exceptions"]
            assert m["steps"]==item["steps"] and m["success"] is item["success"]
            video = d/"simulator_rollout.mp4"
            assert video.is_file() == (uid in p["video_cases"])
            results.append(dict(case_id=uid,task_index=q["task_index"],suite=q["suite"],category=q["category"],
               refresh=m["success"],native=q["success"],refresh_steps=m["steps"],native_steps=q["steps"],
               executed_sha256=sha(d/"actions.npy"),planned_sha256=sha(d/"planned_chunks.npy"),
               metadata_sha256=sha(d/"metadata.json"),video=str(video) if video.is_file() else None))
    assert [x["case_id"] for x in results] == p["cases"]
    metrics = {}
    for group in ("Clean","plus","Light Conditions","Background Textures","Sensor Noise"):
        rows = [r for r in results if group in (r["suite"],r["category"])]
        metrics[group] = dict(n=len(rows),refresh=sum(r["refresh"] for r in rows),native=sum(r["native"] for r in rows),
                             gains=sum(r["refresh"]>r["native"] for r in rows),
                             regressions=sum(r["refresh"]<r["native"] for r in rows),
                             paired_task_95pp=cluster_interval([dict(r,arm=k,success=r[k]) for r in rows for k in ("refresh","native")],"native","refresh"))
    path = OUT/"verified.json"
    write(path,dict(utc=now(),plan=p["identity_sha256"],development_only=True,
                    clean_only_policy=True,new_score_count=140,metrics=metrics,rows=results))
    archive(path,results)
    print(metrics,flush=True)


def archive(path,results):
    from v111_scratch_multilayer_head.common import storage_snapshot_lock
    from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
    from v282_placement_policy.finalize import stage_checkpoint
    from v288_residual_release_policy import capacity as ledger, production as residual
    from v110_key_selected_evaluation.dispatch_ood import observe

    bundle = OUT/"native_refresh4_evidence.tar.gz"
    assert len(results) == 140
    evidence = ("actions.npy","planned_chunks.npy","action_trace.json","reset.json","metadata.json",
                "canonical_start_guard.json","raw_initial_state_guard.json","policy_timing.json","initial_sim_state.npy")
    with tarfile.open(bundle,"x:gz",compresslevel=6) as out:
        out.add(path,arcname=path.name)
        out.add(PLAN,arcname=PLAN.name)
        for i,r in enumerate(results):
            folder = OUT/f"shard{i//20}"/r["case_id"]
            files = [folder/f for f in evidence]
            if r["video"]:
                files.append(Path(r["video"]))
            for f in files:
                out.add(f,arcname=str(f.relative_to(OUT)))
    checksum = sha(bundle)
    target = SHARED/"assets/cosmos_visual_alignment"/BASE.name/bundle.name
    with storage_snapshot_lock():
        room = ledger.capacity()
        final_job = read(residual.OUT/"submission.json")["finalize_job"]
        remaining = 0
        if observe(final_job) != ("COMPLETED","0:0"):
            remaining = sum(ledger.available(residual.ASSETS/"training"/f,TRAIN_BYTES)
                            for f in ("checkpoint_12500.pt.gz","checkpoint_15000.pt.gz"))
            remaining += ledger.available(residual.ASSETS/"evaluation",EVAL_BYTES)
        forecast = room["projected_bytes"] + remaining + bundle.stat().st_size + 4096
        eligible = room["admitted"] and forecast <= room["limit"]
        if eligible:
            stage_checkpoint(bundle,target)
            assert sha(target) == checksum
    write(OUT/"archive_receipt.json",dict(utc=now(),admitted=eligible,projected_bytes=forecast,
          capacity_limit=room["limit"],bytes=bundle.stat().st_size,sha256=checksum,asset=str(target if eligible else bundle)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze","score","audit"))
    cli.add_argument("args",nargs="*")
    opts = cli.parse_args()
    if opts.stage == "score":
        score(int(opts.args[0]))
    elif opts.stage == "audit":
        audit(*opts.args)
    else:
        freeze()
