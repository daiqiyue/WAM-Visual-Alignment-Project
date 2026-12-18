"""Compare early and late action readers with the identical clean calibration."""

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
from v376_spatial_band_causality.probe import packed, rms
from v378_state_conditioned_memory import condition
from v380_multiband_state_memory import operators, screen as reference


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
READERS = {"early_four": (0, 1, 2, 3), "late_four": (4, 5, 6, 7)}
READER_EVIDENCE = BASE.parent / "v379_background_reader_depth/head_tail_readback.json"


def freeze():
    assert not PLAN.exists()
    earlier = reference.checked()
    summary = read(reference.BASE / "verified.json")
    assert summary["plan"] == earlier["identity_sha256"] and summary["results"]["all_bands"]["passes"]
    assert summary["plus_inputs"] == summary["optimizer_updates"] == 0
    assert sha(summary["fit"]) == summary["fit_sha256"]
    evidence = read(READER_EVIDENCE)
    assert evidence["results"]["first"]["last_two_lower"] == 20
    baseline = reference.BASE / f"GPU_{summary['job']}/completed.json"
    assert sha(baseline) == summary["source_sha256"]
    files = (Path(__file__), BASE/"GPU.sbatch", BASE/"AUDIT.sbatch", reference.PLAN,
             reference.BASE/"verified.json", Path(operators.__file__), READER_EVIDENCE, baseline)
    p = dict(utc=now(), checkpoint=earlier["checkpoint"], calibration=summary["fit"],
             calibration_sha256=summary["fit_sha256"], action_reference=str(baseline),
             validation=earlier["validation"], readers=READERS, cap=earlier["clean_limit"],
             scope="matching reader count and same source calibration, report realized dose separately",
             fit_only_original_clean=True, new_fit_windows=0, optimizer_updates=0,
             sources={str(f):sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print("LOCKED_MATCHED_READER_BANDS",p["identity_sha256"],flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    assert p["fit_only_original_clean"] and p["new_fit_windows"]==p["optimizer_updates"]==0
    return p


@torch.no_grad()
def run():
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p,spec = checked(),gallery.checked()
    out = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    assert sha(p["calibration"]) == p["calibration_sha256"]
    bank = condition.load(p["calibration"],"cuda")
    rt = native.restored(out,p,spec["source_checkpoint"],spec)
    fingerprint = FrozenCheckpointFingerprint()
    before = fingerprint(rt.model)
    assert before == spec["source_checkpoint"]["fingerprint"]
    rt.model.eval().requires_grad_(False)
    archive = {r["index"]:r for r in read(p["action_reference"])["rows"]}
    dataset = Windows("validation")
    modes = operators.basis("cuda")
    indices = spatial.POSITIONS.to("cuda").reshape(-1)
    results = []
    for i in p["validation"]:
        item = dataset.get(i)
        assert item["split"] == "validation" and item["episode_index"] == archive[i]["episode"]
        current,seed = item["current"],168000+i
        old = native.memory(rt,current,seed)
        raw = native.action(rt,current,seed,old)
        coeff = spatial.project(old,modes)
        original = packed(old,indices)
        error = {"native":losses(rt,raw,item)}
        np.testing.assert_allclose(error["native"],archive[i]["errors"]["native"],atol=1e-9,rtol=2e-6)
        observed = {}
        for arm,readers in READERS.items():
            modified,counts,support = operators.transform(old,modes,coeff,bank[current.instruction],
                                                         current.proprio,readers=readers)
            assert all(torch.equal(a[:,392:],b[:,392:]) for a,b in zip(old,modified,strict=True))
            assert all(torch.equal(old[j],modified[j]) for j in range(8) if j not in readers)
            change = packed(modified,indices)-original
            actual_views = int(change.flatten(-2).any(-1).sum())
            assert 0<=actual_views<=8
            action = native.action(rt,current,seed,modified) if actual_views else raw
            error[arm] = losses(rt,action,item)
            observed[arm] = dict(support=support, edited_views=actual_views, bands=counts,
                                 realized_rms=float(rms(change)), changed_actions=not np.array_equal(action,raw))
        results.append(dict(index=i,episode=item["episode_index"],error=error,observed=observed))
    assert fingerprint(rt.model) == before and dataset.coverage_report()["unique_episodes"]==71
    write(out/"completed.json",dict(utc=now(),node=node["NodeList"],plan=p["identity_sha256"],
                                    rows=results,calibration_sha256=p["calibration_sha256"],
                                    frozen=True,optimizer_updates=0,plus_inputs=0))


def audit(job):
    slurm_done(job)
    p = checked()
    path = BASE/f"GPU_{job}/completed.json"
    d = read(path)
    assert d["frozen"] and d["optimizer_updates"]==d["plus_inputs"]==0
    assert d["plan"]==p["identity_sha256"] and d["calibration_sha256"]==p["calibration_sha256"]
    assert sha(p["calibration"]) == p["calibration_sha256"]
    rows = d["rows"]
    assert [r["index"] for r in rows]==p["validation"]
    episodes = defaultdict(list)
    for r in rows: episodes[r["episode"]].append(r)
    assert len(episodes)==71
    grouped = lambda a: np.array([np.mean([r["error"][a] for r in ep],axis=0) for ep in episodes.values()])
    native = grouped("native").mean(0)
    result = {}
    for arm in READERS:
        v = [r["observed"][arm] for r in rows]
        ratio = grouped(arm).mean(0)/native
        changes = [x["realized_rms"] for x in v if x["edited_views"]]
        assert all(x["support"] or x["edited_views"]==0 for x in v)
        result[arm] = dict(passes=bool((ratio<=p["cap"]).all()), relative_action_mae=ratio.tolist(),
                           changed_windows=sum(x["changed_actions"] for x in v),
                           active_windows=sum(x["edited_views"]>0 for x in v),
                           median_nonzero_correction_rms=float(np.median(changes)) if changes else None)
    proof = dict(utc=now(),job=job,plan=p["identity_sha256"],source_sha256=sha(path),
                 results=result,fit=p["calibration"],fit_sha256=p["calibration_sha256"],
                 fit_original_clean_only=True,plus_inputs=0,optimizer_updates=0,windows=142,episodes=71)
    write(BASE/"verified.json",proof)
    print(proof,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","run","audit"))
    parser.add_argument("args",nargs="*")
    a=parser.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[a.mode](*a.args)
