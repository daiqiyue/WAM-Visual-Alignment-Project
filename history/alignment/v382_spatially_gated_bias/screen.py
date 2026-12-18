"""Independent clean check for corroborated camera-mean correction."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v378_state_conditioned_memory import condition
from v380_multiband_state_memory import screen as multiband

from . import operators


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARMS = {"spatially_gated_bias": (0,1,2)}
EVIDENCE = BASE.parent/"v381_matched_reader_bands/full_band_flip_trace_20261122T115019Z.json"


def freeze():
    assert not PLAN.exists()
    operators.fixture()
    ref = multiband.checked()
    proof = read(multiband.BASE/"verified.json")
    assert proof["plan"] == ref["identity_sha256"] and proof["plus_inputs"] == 0
    assert proof["results"]["all_bands"]["passes"] and sha(proof["fit"]) == proof["fit_sha256"]
    prior = read(EVIDENCE)
    assert prior["rows"] and all(r["first_trigger_counts"][0]>0 and sum(r["first_trigger_counts"][1:])==0
                                 for r in prior["rows"])
    src = (Path(__file__),Path(operators.__file__),BASE/"GPU.sbatch",BASE/"AUDIT.sbatch",
           multiband.PLAN,multiband.BASE/"verified.json",EVIDENCE)
    design = dict(utc=now(),checkpoint=ref["checkpoint"],fit=proof["fit"],fit_sha256=proof["fit_sha256"],
                  validation=ref["validation"],clean_limit=ref["clean_limit"],
                  route="camera-mean edit requires coarse or mid trigger in same reader and camera",
                  fixed_comparison="native and ungated all-eight v380, light primary, other categories recorded",
                  exposure="diagnosis used exposed rollout outcomes; no Plus data in calibration",
                  optimizer_updates=0,new_fit_windows=0,sources={str(f):sha(f) for f in src})
    design["identity_sha256"] = digest(design)
    write(PLAN,design)
    print("LOCKED_SPATIALLY_GATED_BIAS",design["identity_sha256"],flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    assert p["optimizer_updates"]==p["new_fit_windows"]==0
    return p


@torch.no_grad()
def run():
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p,spec = checked(),gallery.checked()
    assert sha(p["fit"])==p["fit_sha256"]
    out = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = native.restored(out,p,spec["source_checkpoint"],spec)
    stamp = FrozenCheckpointFingerprint()
    before = stamp(rt.model)
    assert before==spec["source_checkpoint"]["fingerprint"]
    rt.model.eval().requires_grad_(False)
    bank = condition.load(p["fit"],"cuda")
    basis = multiband.operators.basis("cuda")
    with (patch.object(multiband,"ARMS",ARMS),
          patch.object(multiband.operators,"transform",operators.transform)):
        rows = multiband.validate(rt,p,basis,bank)
    assert stamp(rt.model)==before
    write(out/"completed.json",dict(utc=now(),node=node["NodeList"],rows=rows,plan=p["identity_sha256"],
                                    frozen=True,fit_sha256=p["fit_sha256"],optimizer_updates=0,plus_inputs=0))


def audit(job):
    slurm_done(job)
    p = checked()
    source = BASE/f"GPU_{job}/completed.json"
    raw = read(source)
    assert raw["frozen"] and raw["optimizer_updates"]==raw["plus_inputs"]==0
    assert raw["fit_sha256"]==p["fit_sha256"]==sha(p["fit"])
    assert raw["plan"]==p["identity_sha256"]
    assert [r["index"] for r in raw["rows"]]==p["validation"]
    g = defaultdict(list)
    arm = next(iter(ARMS))
    observations = []
    for r in raw["rows"]:
        g[r["episode"]].append([r["errors"]["native"],r["errors"][arm]])
        observations.append(r["evidence"][arm])
    assert len(g)==71
    native,gated = np.array([np.array(group).mean(0) for group in g.values()]).mean(0)
    ratio = gated/native
    proof = dict(utc=now(),job=job,plan=p["identity_sha256"],fit=p["fit"],fit_sha256=p["fit_sha256"],
                 source_sha256=sha(source),results={arm:dict(passes=bool((ratio<=p["clean_limit"]).all()),
                    ratios=ratio.tolist(),changed_windows=sum(x["action_changed"] for x in observations),
                    edited_layer_views_by_band=np.sum([x["edited_layer_views"] for x in observations],axis=0).tolist())},
                 clean_windows=142,clean_episodes=71,plus_inputs=0,optimizer_updates=0)
    write(BASE/"verified.json",proof)
    print(proof,flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","run","audit"))
    p.add_argument("args",nargs="*")
    a=p.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[a.mode](*a.args)
