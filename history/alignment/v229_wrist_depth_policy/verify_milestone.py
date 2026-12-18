"""Compare a real depth-policy clean milestone on identical held-out examples."""

from argparse import ArgumentParser
from collections import defaultdict
import json

import numpy as np

from v33.common import now, sha, write
from v227_clean_metric_geometry.depth import read

from .prepare import NATIVE, OUT, START, checked


def comparison(old,new):
    left, right = (np.asarray([np.mean(x) for x in r.values()]) for r in (old,new))
    assert list(old)==list(new)
    change = right-left
    draws = np.random.default_rng(229).integers(0,len(change),size=(10000,len(change)))
    return dict(episodes=len(change),initial=float(left.mean()),current=float(right.mean()),
                relative_change_percent=float(100*(right.mean()/left.mean()-1)),
                paired_delta_95=np.quantile(change[draws].mean(axis=1),[.025,.975]).tolist())


def verify(step):
    plan = checked()
    job = read(OUT/"submission.json")["training_job"]
    out = OUT/f"GPU_{job}"
    sources = [out/f"validation_{START}.json",out/f"validation_{step}.json"]
    initial,actual = map(read,sources)
    added = step-START
    with (out/"updates.jsonl").open() as stream:
        trace = [json.loads(next(stream)) for _ in range(added)]
    assert initial["action_windows"]==read(NATIVE/"initial.json")["action_windows"]
    for a,b in zip(trace,plan["schedule"][:added],strict=True):
        assert (a["step"],a["key"])==(b["index"]+1,b["key"])
        assert (a["depth"] is None)==(b["wrist"] is None)
        if b["wrist"] is not None:
            assert np.isfinite(a["depth"]) and a["weighted_depth_gradient"]>0
    sources_for_action = [initial,actual]
    native = NATIVE/f"validation_{step}.json"
    if native.exists():
        sources.append(native)
        sources_for_action.append(read(native))
    result = {}
    for name in ("mae","first_four"):
        local = []
        for validation in sources_for_action:
            r = defaultdict(list)
            assert [v["key"] for v in validation["action_windows"]]==[v["key"] for v in initial["action_windows"]]
            for row in validation["action_windows"]:
                r[row["key"].split(":")[0]].append(row[name])
            local.append(r)
        result[name] = dict(versus_initial=comparison(*local[:2]))
        if len(local)==3:
            result[name]["versus_matched_native_at_same_step"] = comparison(local[2],local[1])
    prior, current = defaultdict(list),defaultdict(list)
    for a,b,e in zip(initial["wrist_depth"],actual["wrist_depth"],plan["held_labels"],strict=True):
        assert a["window"]==b["window"]==e["window"] and a["target"]==b["target"]
        assert a["geometry"]==b["geometry"] and a["sign_valid"]==b["sign_valid"]
        ep = a["window"]["episode_index"]
        prior[ep].extend(abs(np.subtract(a["prediction"],a["target"])))
        current[ep].extend(abs(np.subtract(b["prediction"],b["target"])))
    assert len(prior)==50 and sum(map(len,prior.values()))==1371
    result["relative_log_depth_mae"] = comparison(prior,current)
    report = OUT/f"verified_clean_{step}.json"
    assert not report.exists()
    write(report,dict(utc=now(),step=step,new_updates=added,job=job,original_clean_only=True,closedloop=False,
                 auxiliary_updates=sum(r["depth"] is not None for r in trace),metrics=result,
                 sources={str(p):sha(p) for p in sources}))
    print(report,result,flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("step",type=int,choices=(10750,12500,15000))
    verify(cli.parse_args().step)
