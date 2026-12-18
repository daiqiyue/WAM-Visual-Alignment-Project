"""Build and check a clean-only bank before choosing where to use it."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v375_current_spatial_envelope import spatial
from v378_state_conditioned_memory import condition, screen as prior

from . import operators


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARMS = {"coarse": (1,), "constant": (0,), "all_bands": (0,1,2)}


def freeze():
    assert not PLAN.exists()
    operators.fixture()
    old = prior.checked()
    groups = {k: dict(instruction=g["instruction"],
                      episodes=[dict(ep, frames=[0,*ep["frames"]]) for ep in g["episodes"]])
              for k,g in old["groups"].items()}
    assert sum(len(ep["frames"]) for g in groups.values() for ep in g["episodes"]) == 1232
    assert all(len(set(ep["frames"])) == 4 for g in groups.values() for ep in g["episodes"])
    paths = (Path(__file__), Path(operators.__file__), BASE/"GPU.sbatch", BASE/"AUDIT.sbatch", prior.PLAN,
             prior.BASE/"verified.json", prior.BASE/"staged_verified.json", prior.BASE/"GPU_7239782/completed.json",
             Path(condition.__file__))
    p = dict(utc=now(), checkpoint=old["checkpoint"], groups=groups, validation=old["validation"],
             clean_limit=old["max_clean_action_ratio"], arm_bands=ARMS,
             modes=operators.FREQUENCIES, fitted_only_original_clean=True, optimizer_updates=0, plus_inputs=0,
             purpose="same-bank DC and coarse controls; fit 25 DCT modes once, screen independent actions",
             sources={str(f):sha(f) for f in paths})
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print("LOCKED_CLEAN_MULTIBAND_STATE_MEMORY", p["identity_sha256"], flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    assert p["fitted_only_original_clean"] and p["optimizer_updates"]==p["plus_inputs"]==0
    return p


def fit(rt,p,modes):
    from v6.data import Windows
    from v273_wrist_region_action_causality import diagnose as native

    clean = Windows("train")
    bank = {}
    for task,group in p["groups"].items():
        coeff, states = defaultdict(list), defaultdict(list)
        for ep in group["episodes"]:
            f, z = [], []
            for t in ep["frames"]:
                row=clean.at(dict(episode_index=ep["episode"],frame=t,task_index=int(task),split="train"))
                obs=row["current"]
                assert row["split"]=="train" and obs.instruction==group["instruction"]
                f.append(spatial.project(native.memory(rt,obs,375000+ep["episode"]*4096+t),modes))
                z.append(obs.proprio)
            coeff[ep["role"]].append(torch.stack(f))
            states[ep["role"]].append(torch.as_tensor(np.stack(z),device=modes.device))
        bank[group["instruction"]]=operators.fit(torch.cat(states["fit"]),torch.cat(coeff["fit"]),
                                                  torch.stack(states["calibrate"]),torch.stack(coeff["calibrate"]))
        print("CLEAN_MULTIBAND_TASK",task,len(coeff["fit"]),len(coeff["calibrate"]),flush=True)
    coverage=clean.coverage_report()
    assert coverage["unique_episodes"]==308 and coverage["unique_windows"]==1232
    return bank,coverage


def validate(rt,p,modes,bank):
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses
    from v273_wrist_region_action_causality import diagnose as native

    data=Windows("validation")
    same = read(prior.BASE/"GPU_7239782/completed.json")
    past = {r["index"]:r for r in same["rows"]}
    rows=[]
    for i in p["validation"]:
        row=data.get(i)
        assert row["split"]=="validation" and row["episode_index"]==past[i]["episode"]
        obs,seed=row["current"],168000+i
        mem=native.memory(rt,obs,seed)
        raw=native.action(rt,obs,seed,mem)
        coeff=spatial.project(mem,modes)
        error={"native":losses(rt,raw,row)}
        np.testing.assert_allclose(error["native"],past[i]["action_mae"]["native"],atol=1e-9,rtol=2e-6)
        evidence={}
        for arm,bands in ARMS.items():
            updated,counts,support=operators.transform(mem,modes,coeff,bank[obs.instruction],obs.proprio,bands)
            action=native.action(rt,obs,seed,updated) if any(counts) else raw
            error[arm]=losses(rt,action,row)
            evidence[arm]=dict(supported=support,edited_layer_views=counts,
                               action_changed=not np.array_equal(action,raw))
        rows.append(dict(index=i,episode=row["episode_index"],task=row["task_index"],errors=error,evidence=evidence))
    assert data.coverage_report()["unique_episodes"]==71
    return rows


@torch.no_grad()
def run():
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    node=allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p,spec=checked(),gallery.checked()
    out=BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt=native.restored(out,p,spec["source_checkpoint"],spec)
    stamp=FrozenCheckpointFingerprint()
    before=stamp(rt.model)
    assert before==spec["source_checkpoint"]["fingerprint"]
    rt.model.eval().requires_grad_(False)
    modes=operators.basis("cuda")
    bank,coverage=fit(rt,p,modes)
    artifact=out/"multiband_bank.npz"
    np.savez_compressed(artifact,**condition.array_dict(bank))
    artifact_sha=sha(artifact)
    write(out/"fit_completed.json",dict(utc=now(),plan=p["identity_sha256"],fit=str(artifact),sha256=artifact_sha,
                                         bytes=artifact.stat().st_size,coverage=coverage,fit_plus_inputs=0,
                                         fit_validation_inputs=0,optimizer_updates=0))
    restored=condition.load(artifact,"cuda")
    assert all(torch.equal(t,restored[name][key]) for name,r in bank.items() for key,t in r.items())
    del bank
    rows=validate(rt,p,modes,restored)
    assert before==stamp(rt.model) and sha(artifact)==artifact_sha
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],fit_sha256=artifact_sha,
                                     node=node["NodeList"],frozen=True,optimizer_updates=0,plus_inputs=0,rows=rows))


def audit(job):
    slurm_done(job)
    p=checked()
    out=BASE/f"GPU_{job}"
    file=out/"completed.json"
    info,raw=read(out/"fit_completed.json"),read(file)
    assert info["plan"]==raw["plan"]==p["identity_sha256"]
    assert info["fit_plus_inputs"]==info["fit_validation_inputs"]==info["optimizer_updates"]==0
    assert raw["frozen"] and raw["optimizer_updates"]==raw["plus_inputs"]==0
    assert raw["fit_sha256"]==info["sha256"]==sha(info["fit"])
    trained={e["episode"] for g in p["groups"].values() for e in g["episodes"]}
    assert len(trained)==308 and sorted(trained)==info["coverage"]["episodes"]
    assert info["coverage"]["unique_windows"]==1232
    rows=raw["rows"]
    assert [r["index"] for r in rows]==p["validation"]
    g=defaultdict(list)
    for r in rows:g[r["episode"]].append(r)
    assert len(g)==71 and not trained.intersection(g)
    keys=("native",*ARMS)
    means={k:np.mean([np.mean([r["errors"][k] for r in group],axis=0) for group in g.values()],axis=0) for k in keys}
    result={}
    for k in ARMS:
        x=[r["evidence"][k] for r in rows]
        ratios=means[k]/means["native"]
        result[k]=dict(action_ratio=ratios.tolist(),passes=bool((ratios<=p["clean_limit"]).all()),
                       supported=sum(r["supported"] for r in x),
                       changed_actions=sum(r["action_changed"] for r in x),
                       active_layer_views_by_band=np.sum([r["edited_layer_views"] for r in x],axis=0).tolist())
    summary=dict(utc=now(),job=job,plan=p["identity_sha256"],fit=info["fit"],fit_sha256=info["sha256"],
                 fit_bytes=info["bytes"],source_sha256=sha(file),windows=142,
                 episodes=71,results=result,plus_inputs=0,optimizer_updates=0)
    write(BASE/"verified.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","run","audit"))
    parser.add_argument("args",nargs="*")
    a=parser.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[a.mode](*a.args)
