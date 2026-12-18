"""Resume a failed hardware shard from individually verified result files."""
from argparse import ArgumentParser
from contextlib import nullcontext
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time
import traceback
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import continue_native as native
from verify_continuation import read_arm

PANEL=native.HERE/"native_panel"
ORIGINAL=native.seeded_packet
PAIR_FIELDS=("handoff_observation_sha256","handoff_physics_sha256","first_packet_sha256")


class ShadowCaptured(Exception):
    def __init__(self,packet,observations):
        self.packet=packet
        self.observations=observations


def render(pipe,tmp,cases):
    from expanded_plus.environment import bind_renderer

    try:
        binding,factory=bind_renderer(tmp/"egl")
        pipe.send(("ready",None))
        with ZipFile(native.SOURCE_ARCHIVE) as archive:
            tapes={cid:(native.initial(archive,v["item"]),native.source_tape(archive,v["item"])) for cid,v in cases.items()}
        while True:
            message=pipe.recv()
            if message[0]=="stop":
                return
            _,case,condition,branch=message
            if condition=="paired_shadow":
                def capture(pipe,obs,instruction,step,anchor,shadow):
                    assert not shadow and step==anchor
                    raise ShadowCaptured(*ORIGINAL(pipe,obs,instruction,step,anchor,True))
                context=patch.object(native,"seeded_packet",capture)
            else:
                context=nullcontext()
            try:
                with context:
                    result,actions=native.trial(pipe,factory,cases[case],tapes[case],condition,branch)
                pipe.send(("result",result,actions))
            except ShadowCaptured as anchor:
                assert condition=="paired_shadow"
                pipe.send(("shadow_done",native.digest(anchor.packet.tobytes()),anchor.observations))
    except Exception:
        pipe.send(("error",traceback.format_exc()))
    finally:
        pipe.close()


def checked_rows(folder,cases):
    retained={}
    for case,item in cases.items():
        for condition,branch in native.ORIGINS:
            src=folder/f"{case}-{condition}.json"
            if src.is_file() and src.with_suffix(".npy").is_file():
                row=native.read(src)
                read_arm(folder,item,condition,branch,row)
                retained[case,condition]=row
    return retained


def freeze(slot,job):
    original=PANEL/f"slot_{slot}.json"
    caseplan=native.read(original)
    failed=native.HERE/f"continue_GPU_{job}"
    assert failed.is_dir() and not (failed/"verified.json").exists()
    retained=checked_rows(failed,caseplan["cases"])
    preserved={}
    for case,condition in retained:
        key=f"{case}-{condition}"
        preserved[key]={ext:native.filehash(failed/f"{key}{ext}") for ext in (".json",".npy")}
    assert len(retained)<len(caseplan["cases"])*len(native.ORIGINS)
    sources=(Path(__file__).resolve(),native.HERE/"recover_panel.sbatch",Path(read_arm.__code__.co_filename).resolve())
    path=PANEL/f"retry_{slot}_{job}.json"
    native.write(path,dict(original_plan=str(original),plan_sha256=native.filehash(original),
                           failed_job=job,assets=preserved,sources={str(p):native.filehash(p) for p in sources}))
    print(path,len(preserved),flush=True)


def run(lock):
    import torch
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    retry=native.read(lock)
    original=Path(retry["original_plan"])
    assert native.filehash(original)==retry["plan_sha256"]
    plan=native.read(original)
    for p,checksum in (plan["sources"]|retry["sources"]).items():
        assert native.filehash(p)==checksum
    assert native.filehash(native.SOURCE_ARCHIVE)==plan["archive_sha256"]
    past=native.HERE/f"continue_GPU_{retry['failed_job']}"
    for key,assets in retry["assets"].items():
        assert all(native.filehash(past/f"{key}{ext}")==d for ext,d in assets.items())
    retained=checked_rows(past,plan["cases"])
    assert {f"{case}-{condition}" for case,condition in retained}==retry["assets"].keys()
    job=live_allocation()["JobId"]
    out=native.HERE/f"recovery_GPU_{job}"
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    with torch.no_grad(),TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR","/tmp")) as folder:
        tmp=Path(folder)
        policy,fp=native.restore_runtime(plan,tmp/"runtime")
        with patch.object(native,"render",render),native.worker(plan["cases"],tmp) as pipe:
            for case,item in plan["cases"].items():
                results={}
                for condition,branch in native.ORIGINS:
                    saved=retained.get((case,condition))
                    if saved is not None:
                        results[condition]=saved
                        continue
                    started=time.monotonic()
                    reset,packets,result=execute(pipe,policy,case,condition,branch,item)
                    row,actions=result[1:]
                    assert row["first_packet_sha256"]==packets[0]["action_sha256"]
                    assert row["executed_sha256"]==native.command_digest(actions)
                    row.update(reset=reset,packets=packets,elapsed=time.monotonic()-started)
                    np.save(out/f"{case}-{condition}.npy",actions)
                    native.write(out/f"{case}-{condition}.json",row)
                    results[condition]=row
                    print("DONE",case,condition,row["success"],row["steps"],flush=True)
                delayed=results["live_delayed"]
                immediate=results["live_immediate"]
                equality=all(delayed[field]==immediate[field] for field in PAIR_FIELDS)
                if not equality:
                    assert (case,"live_delayed") in retained and (case,"live_immediate") not in retained
                    assert delayed["first_native_executed_at"] is None and len(delayed["packets"])==1
                    assert delayed["handoff_physics_sha256"]==immediate["handoff_physics_sha256"]
                    _,packets,shadow=execute(pipe,policy,case,"paired_shadow","live_goal",item)
                    assert len(packets)==1 and shadow[0]=="shadow_done"
                    assert shadow[1]==immediate["first_packet_sha256"]==packets[0]["action_sha256"]
                    assert shadow[2]==immediate["handoff_observation_sha256"]==packets[0]["observed_hashes"]
                    native.write(out/f"{case}-shadow.json",dict(
                        handoff={k:immediate[k] for k in PAIR_FIELDS},packets=packets,actual_commands_added=0,
                        original_tape_sha256=delayed["executed_sha256"]))
        assert fp(policy.runtime.model)==plan["point"]["fingerprint"]
    native.write(out/"verified.json",dict(retry_lock=str(lock.resolve()),retry_sha256=native.filehash(lock),
                                         plan_sha256=native.filehash(original),job=job,protected_cases_read=0,
                                         training_updates=0,cases=len(plan["cases"])))


def execute(pipe,policy,case,condition,branch,item):
    import torch

    print("READY",case,condition,flush=True)
    reset=policy.reset()
    assert reset["counter"]==reset["reference_cache_entries_after"]==0
    torch.manual_seed(7)
    random.seed(7)
    anchor=item["registry"]["anchors"][branch]["restart_commands"]
    packets=[]
    pipe.send(("trial",case,condition,branch))
    while True:
        assert pipe.poll(360),f"render transport timeout for {case}/{condition}"
        msg=pipe.recv()
        if msg[0]=="error":
            raise RuntimeError(msg[1])
        if msg[0] in ("result","shadow_done"):
            return reset,packets,msg
        kind,step,seed,observation,current,shadow=msg
        assert kind=="predict" and seed==7+(step-anchor)//native.REPLAN
        assert not packets or step>packets[-1]["step"]
        assert shadow==(condition in ("live_delayed","paired_shadow") and step==anchor)
        rng0,rng1=torch.get_rng_state(),torch.cuda.get_rng_state()
        packet=policy.runtime.predict_action(current,seed)
        assert torch.equal(rng0,torch.get_rng_state()) and torch.equal(rng1,torch.cuda.get_rng_state())
        assert packet.shape==(8,7) and np.isfinite(packet).all()
        packets.append(dict(step=step,shadow=shadow,observed_hashes=observation,video_seed=seed,
                            action_seed=seed+1,action_sha256=native.digest(packet.tobytes())))
        pipe.send(("packet",packet))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--freeze",nargs=2,type=int)
    p.add_argument("--lock",type=Path)
    option=p.parse_args()
    if option.freeze:
        freeze(*option.freeze)
    else:
        run(option.lock)
