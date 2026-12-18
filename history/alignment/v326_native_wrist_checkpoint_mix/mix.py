"""Screen a frozen wrist-memory combination of two clean-trained checkpoints."""

from argparse import ArgumentParser
from pathlib import Path
import os

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v273_wrist_region_action_causality import diagnose as native


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ALIGN = BASE.parent
DONOR = ALIGN/"v119_wrist_change"
ANCHOR = ALIGN/"v184_query_free_wrist_policy/development"
TABLE = np.arange(784).reshape(2,14,2,14)
WRIST = {"current_wrist":TABLE[0,:,1,:].ravel(),"future_wrist":TABLE[1,:,1,:].ravel(),"wrist_both":TABLE[:,:,1,:].ravel()}
CONTROLS = {"external_both":TABLE[:,:,0,:].ravel(),"whole_donor_memory":TABLE.ravel()}
MODES = {**WRIST,**CONTROLS}
ARMS = ("anchor","donor",*MODES)
ALLOW = 1.03


def freeze():
    from v259_gallery_attention import probe

    anchor=probe.checked(); src=anchor["source_checkpoint"]
    donor=read(DONOR/"stage_20000.json"); proof=read(DONOR/"verified_20000.json")
    cp=donor["checkpoint"]
    assert proof["receipt_sha256"]==sha(DONOR/"stage_20000.json") and proof["checkpoint"]==cp["receipt"]
    assert cp["exact_optimizer_rng_parameter_restore"] and cp["exact_actions_after_restore"]
    donor_train=DONOR/"production_plan.json"
    assert read(donor_train)["clean_train_only"] and read(anchor["checkpoint_plan"])["original_clean_only"]
    assert donor["plan_sha256"]==proof["plan_sha256"]==read(donor_train)["identity_sha256"]
    a=ANCHOR/"verified_shard0.json"; b=DONOR/"paired_eval/20000/change_weighted_wrist/verified_shard0.json"
    anchors={k:read(f)["rows"][0] for k,f in (("anchor",a),("donor",b))}
    assert anchors["anchor"]["case_id"]==anchors["donor"]["case_id"]=="clean_t00_i07"
    assert anchors["anchor"]["checkpoint_sha256"]==src["receipt"]["sha256"] and anchors["donor"]["checkpoint_sha256"]==cp["receipt"]["sha256"]
    fixture={}
    for k,r in anchors.items():
        directory=Path(r["metadata"]).parent
        actions,obs=directory/"actions.npy",directory/"first_current_before_guard.npz"
        assert sha(actions)==r["executed_action_array_sha256"]
        fixture[k]=dict(obs=str(obs),actions=str(actions),seed=r["policy_seed"], obs_sha256=sha(obs),action_sha256=sha(actions))
    assert fixture["anchor"]["obs_sha256"]==fixture["donor"]["obs_sha256"]
    p=dict(utc=now(), native=src, donor=cp, donor_plan=str(donor_train),
           fixture=fixture, validation=anchor["validation_indices"], checkpoint_plan=anchor["checkpoint_plan"],
           original_clean_only=True, no_plus_inputs=True, optimizer_updates=0,
           candidate_slots={k:x.tolist() for k,x in WRIST.items()},
           selection="lowest first-four action MAE among wrist slots with whole and prefix clean MAE <= 1.03x anchor",
           allowed_clean_ratio=ALLOW,
           sources={str(f):sha(f) for f in (Path(__file__),BASE/"GPU.sbatch",BASE/"CPU.sbatch",probe.PLAN,
               a,b,DONOR/"stage_20000.json",DONOR/"verified_20000.json",donor_train,Path(anchor["checkpoint_plan"]))})
    p["identity_sha256"]=digest(p)
    assert len(p["validation"])==142 and not PLAN.exists()
    write(PLAN,p)


def checked():
    p=read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


class PairedMemory:
    def __init__(self,rt,p):
        import torch
        from v92_checkpoint_io.checkpoint import decompress,stream_sha
        from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

        self.rt=rt
        self.params={k:q for k,q in rt.model.named_parameters() if q.requires_grad}
        self.fingerprint=FrozenCheckpointFingerprint()
        self.native_digest=p["native"]["fingerprint"]
        assert self.fingerprint(rt.model)==self.native_digest and len(self.params)==336
        r=p["donor"]["receipt"]; path=Path(r["path"])
        assert path.stat().st_size==r["bytes"] and sha(path)==r["sha256"]
        with path.open("rb") as f: raw=decompress(f)
        assert raw.getbuffer().nbytes==r["uncompressed_bytes"] and stream_sha(raw)==r["uncompressed_sha256"]
        payload=torch.load(raw,map_location="cpu",weights_only=False)
        train=read(p["donor_plan"])
        assert payload["version"]=="v84_head_fit_v1" and payload["plan_sha256"]==train["identity_sha256"]
        assert payload["sources"]==train["sources"] and payload["step"]==20000
        for k in ("C0","mode","seed","initial_action_and_bridge_sha256","action_dtype","action_parameters","action_trainable_parameters"):
            assert payload["initialization"][k]==rt.initialization[k],k
        values=payload["parameters"]
        assert set(values)==set(self.params)
        self.values={"anchor":{k:v.detach().clone() for k,v in self.params.items()},"donor":{}}
        for k,q in self.params.items():
            v=values[k];assert v.shape==q.shape and v.dtype==q.dtype and torch.isfinite(v).all(),k
            self.values["donor"][k]=v.to(q.device)
        self.mode="anchor"
        rt.model.eval().requires_grad_(False)
        self.set("donor")
        assert self.fingerprint(rt.model)==p["donor"]["parameter_sha256"]
        self.set("anchor")
        assert self.fingerprint(rt.model)==self.native_digest

    def set(self,mode):
        if self.mode==mode:
            return
        for k,q in self.params.items():
            q.copy_(self.values[mode][k])
        self.mode=mode

    def replay(self,current,seed,mode):
        self.set(mode)
        try:
            return native.action(self.rt,current,seed,native.memory(self.rt,current,seed))
        finally:
            self.set("anchor")

    def both(self,current,seed):
        assert self.mode=="anchor"
        a=native.memory(self.rt,current,seed)
        self.set("donor")
        try:
            b=native.memory(self.rt,current,seed)
            donor=native.action(self.rt,current,seed,b)
        finally:
            self.set("anchor")
        return dict(anchor=native.action(self.rt,current,seed,a),donor=donor,
            **{k:native.action(self.rt,current,seed,native.swap(b,a,where)) for k,where in MODES.items()})


def run():
    from time import monotonic
    import torch
    from v6.data import Windows
    from v124_future_noise_medoid import screen
    from v124_future_noise_medoid.consensus import normalized_actions
    from v259_gallery_attention import probe
    from wrappers.models import CurrentObservation

    allocation(); assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked(); src=probe.checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}";out.mkdir()
    rt=native.restored(out,{"checkpoint":p["native"]["receipt"]["sha256"]},p["native"],src)
    rows=[]
    with torch.no_grad():
        blend=PairedMemory(rt,p)
        for mode,saved in p["fixture"].items():
            assert sha(saved["obs"])==saved["obs_sha256"] and sha(saved["actions"])==saved["action_sha256"]
            with np.load(saved["obs"],allow_pickle=False) as a:
                ob=CurrentObservation(a["image"],a["wrist_image"],a["proprio"],str(a["instruction"].item()))
            old=np.load(saved["actions"],allow_pickle=False)[:8].copy()
            old[:,6]=old[:,6]<0
            np.testing.assert_array_equal(blend.replay(ob,saved["seed"],mode),old)
            print("ORIGINAL_ACTION_EXACT",mode,flush=True)
        val=Windows("validation")
        for index in p["validation"]:
            x=val.get(index);assert x["split"]=="validation"
            start=monotonic(); choices=blend.both(x["current"],900+index)
            details={k:screen.losses(normalized_actions(a,rt.adapter.stats),x["actions"],x["action_mask"]) for k,a in choices.items()}
            rows.append(dict(index=index,episode=x["episode_index"],task=x["task_index"],loss=details,
                changed_from_anchor={k:bool(np.any(a!=choices["anchor"])) for k,a in choices.items()},seconds=monotonic()-start))
            if len(rows)%20==0:
                print("CLEAN_CHECKPOINT_MIX",len(rows),flush=True)
        assert blend.mode=="anchor" and blend.fingerprint(rt.model)==blend.native_digest
    write(out/"completed.json",dict(plan=p["identity_sha256"],fixture_exact=True,original_weights_exact=True,
                                       optimizer_updates=0,no_plus_read=True,rows=rows))


def audit(job):
    slurm_done(job); p=checked(); path=BASE/f"GPU_{job}/completed.json"; raw=read(path)
    assert raw["plan"]==p["identity_sha256"] and raw["fixture_exact"] and raw["original_weights_exact"]
    assert raw["optimizer_updates"]==0 and raw["no_plus_read"]
    rows=raw["rows"]
    assert [r["index"] for r in rows]==p["validation"] and len({r["episode"] for r in rows})==71
    base=np.mean([r["loss"]["anchor"] for r in rows],axis=0)
    summary={}
    for mode in ARMS:
        scores=np.mean([r["loss"][mode] for r in rows],axis=0)
        assert np.isfinite(scores).all()
        ratios=scores/base
        summary[mode]=dict(mae=scores.tolist(),ratio_to_anchor=ratios.tolist(),changed=sum(r["changed_from_anchor"][mode] for r in rows),
                           clean_eligible=mode in WRIST and bool((ratios<=ALLOW).all()))
    eligible=[m for m in WRIST if summary[m]["clean_eligible"]]
    selected=min(eligible,key=lambda m:summary[m]["mae"][1]) if eligible else None
    f=BASE/"verified.json"; assert not f.exists()
    write(f,dict(utc=now(),plan=p["identity_sha256"],source_sha256=sha(path),scores=summary,selected=selected,
                 measured_windows=len(rows),no_plus_read=True,training_updates=0))
    print(summary,selected,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__);parser.add_argument("stage",choices=("freeze","run","audit"));parser.add_argument("args",nargs="*")
    p=parser.parse_args();{"freeze":freeze,"run":run,"audit":audit}[p.stage](*p.args)
