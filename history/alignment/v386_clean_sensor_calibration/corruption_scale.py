"""Describe where fixed paired image differences reside after sensor calibration is locked."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from v33.common import now,sha,write
from .initial_diagnostic import ANCHOR,observation
from . import screen


LEVELS = ((0,0),(1,4),(5,16),(17,64),(65,255))


def attributes(clean, changed):
    x,y = clean.astype(np.float64),changed.astype(np.float64)
    difference = y-x
    power = float(np.mean(difference**2))
    assert power>0
    amplitudes = np.stack([cv2.dct(difference[:,:,c].copy()) for c in range(3)],axis=-1)
    spectral_indices = np.maximum.outer(np.arange(256),np.arange(256))
    energy = [(amplitudes[(spectral_indices>=lo)&(spectral_indices<=hi)]**2).sum() for lo,hi in LEVELS]
    np.testing.assert_allclose(sum(energy),power*difference.size,rtol=1e-10)
    x_mean,y_mean = x.mean((0,1)),y.mean((0,1))
    y0 = y-y_mean
    slopes = np.mean((x-x_mean)*y0,axis=(0,1))/np.maximum(np.mean(y0**2,axis=(0,1)),1e-8)
    predicted = (y0*slopes+x_mean).clip(0,255)
    chroma = difference-difference.mean(-1,keepdims=True)
    return dict(original_rmse=power**.5,spatial_energy_fractions=(np.array(energy)/sum(energy)).tolist(),
                unique_chroma_energy_fraction=float(np.mean(chroma**2)/power),
                privileged_global_affine_oracle_rmse=float(np.mean((x-predicted)**2)**.5),
                near_extremes_fraction_clean=float(((x<=1)|(x>=254)).mean()),
                near_extremes_fraction_variant=float(((y<=1)|(y>=254)).mean()))


def run():
    cv2.setNumThreads(1)
    bank = screen.artifact()
    proof = screen.read(screen.BASE/"fixed_start_diagnostic.json")
    assert proof["fit_sha256"] == sha(bank)
    sources = [ANCHOR/f"verified_shard{i}.json" for i in range(7)]
    rows = [r for f in sources for r in screen.read(f)["rows"]]
    clean = {(r["task_index"],r["init_state_id"]):observation(r) for r in rows if r["suite"]=="clean"}
    selected = {r["case"]:r for k,v in proof["rows"].items() if k!="Clean" for r in v}
    assert len(selected)==120 and len(clean)==20
    result = defaultdict(list)
    for r in rows:
        if r["case_id"] not in selected:
            continue
        case = r["case_id"]
        target,_,start,clean_hash = clean[(r["task_index"],r["init_state_id"])]
        image,_,guard,image_hash = observation(r)
        checked = selected[case]
        assert checked["matched_state"] and all(guard[k]==start[k] for k in ("post_warmup_simulator_state_sha256","proprio_sha256","instruction"))
        assert checked["comparison_clean_hash"]==clean_hash and checked["evidence_hash"]==image_hash
        record = attributes(target,image)
        assert np.isclose(record["original_rmse"],checked["original_error"])
        result[r["category"]].append(dict(case=case,**record))
    stats = {}
    for cat,rows in result.items():
        assert len(rows)==40
        summary = {key:np.median([r[key] for r in rows],axis=0).tolist()
                   for key in rows[0] if key!="case"}
        summary["median_fraction_at_frequencies_at_most_16"] = float(
            np.median([sum(r["spatial_energy_fractions"][:3]) for r in rows]))
        stats[cat] = summary
    output = screen.BASE/"corruption_scale_diagnostic.json"
    assert not output.exists()
    write(output,dict(utc=now(),scope="exposed paired starting images only; oracle transform uses target and is diagnostic only",
                      frequency_groups=[list(v) for v in LEVELS],summary=stats,rows=dict(result),fit_sha256=sha(bank),
                      source_pixel_diagnostic_sha256=sha(screen.BASE/"fixed_start_diagnostic.json"),
                      sources={str(s):sha(s) for s in sources},optimizer_updates=0,new_rollouts=0))
    print(stats,flush=True)


if __name__=="__main__":
    run()
