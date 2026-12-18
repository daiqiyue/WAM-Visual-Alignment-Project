"""Independently bind matched optimizer updates and held-out effects to Slurm."""

from collections import defaultdict
import json
import subprocess
import sys

import numpy as np

from v33.common import now, sha, write
from .experiment import ARMS, BASE, START, checked, read


def pairs(control, candidate):
    values = defaultdict(list)
    for a,b in zip(control["contact_windows"],candidate["contact_windows"],strict=True):
        identity = ("episode","task","frame")
        assert all(a[k]==b[k] for k in identity)
        pixels = np.mean(b["error_px"]) - np.mean(a["error_px"])
        values[a["episode"]].append([b["nll"]-a["nll"],pixels])
    assert len(values)==27
    difference = np.asarray([np.asarray(values[episode]).mean(0) for episode in sorted(values)])
    draws = np.random.default_rng(215).integers(0,len(difference),size=(10000,len(difference)))
    return dict(episodes=len(values),mean=difference.mean(0).tolist(),
                episode95=np.quantile(difference[draws].mean(1),[.025,.975],axis=0).tolist(),
                metrics=["negative_log_likelihood","pixel_error"],by_episode={k:v for k,v in sorted(values.items())})


def audit(array):
    plan = checked()
    output = subprocess.check_output(
        ["sacct","-X","-j",array,"-n","-P","-o","JobIDRaw,JobID,State,ExitCode,NodeList"],text=True,
    )
    jobs = {}
    for line in output.splitlines():
        raw,tag,state,exitcode,node = line.split("|")
        if tag.startswith(array+"_"):
            assert (state,exitcode)==("COMPLETED","0:0")
            jobs[ARMS[int(tag.split("_")[-1])]] = (raw,node)
    assert set(jobs)==set(ARMS)
    result, initial, validation, traces = {},{}, {},{}
    for arm,(job,node) in jobs.items():
        folder = BASE/f"GPU_{job}_{arm}"
        receipt = folder/"completed.json"
        r = read(receipt)
        assert (r["job"],r["arm"],r["node"],r["plan"])==(job,arm,node,plan["identity_sha256"])
        assert r["initial_model"] != r["final_model"] and all(r["recovery"].values())
        assert r["step"]==START+plan["steps_per_arm"] and r["original_clean_only"]
        assert r["team_disk_writes"]==r["new_rollouts"]==0 and not r["teacher_in_policy"]
        for name,key in (("updates.jsonl","update_sha256"),("initial.json","initial_sha256"),("final.json","final_sha256")):
            assert sha(folder/name)==r[key]
        t = [json.loads(line) for line in (folder/"updates.jsonl").read_text().splitlines()]
        assert len(t)==plan["steps_per_arm"]
        for row, expected in zip(t,plan["schedule"][:len(t)],strict=True):
            assert row["step"] == expected["index"]+1 and row["key"] == expected["reference"]["key"]
            assert (row["auxiliary"] is None) == (expected["label"] is None)
            assert all(np.isfinite(row[k]) for k in ("action","video","auxiliary") if row[k] is not None)
        assert r["coverage"]["split"]=="train" and r["coverage"]["unique_episodes"]==308
        result[arm] = dict(job=job,receipt_sha256=sha(receipt),initial_model=r["initial_model"],weight=r["weight"],
                           gradient=r["video_gradient"],updates=len(t),clean_episodes=r["coverage"]["unique_episodes"])
        initial[arm],validation[arm],traces[arm] = read(folder/"initial.json"),read(folder/"final.json"),t
    x,y = (result[a] for a in ARMS)
    assert x["initial_model"]==y["initial_model"] and x["gradient"] is None and x["weight"]==0
    assert y["gradient"]["video_lora_gradient"]>0 and y["gradient"]["only_current_visible_tokens_direct"]
    assert y["weight"]==plan["weight"]
    assert initial[ARMS[0]]==initial[ARMS[1]]
    assert [r["key"] for r in traces[ARMS[0]]] == [r["key"] for r in traces[ARMS[1]]]
    a,b = (validation[x] for x in ARMS)
    assert [w["key"] for w in a["action_windows"]]==[w["key"] for w in b["action_windows"]]
    assert len(a["action_windows"])==142 and len(a["contact_windows"])==32
    report = dict(utc=now(),job_array=array,plan=plan["identity_sha256"],original_clean_only=True,arms=result,
                  action_mae={x:validation[x]["action_mae"] for x in ARMS},
                  early_action_mae={x:validation[x]["first_four"] for x in ARMS},
                  contact_difference=pairs(a,b),initial_all_scores_equal=True,team_disk_writes=0,new_rollouts=0)
    assert not (BASE/"verified.json").exists()
    write(BASE/"verified.json",report)
    print({k:v for k,v in report.items() if k!="contact_difference"},flush=True)
    print({k:v for k,v in report["contact_difference"].items() if k!="by_episode"},flush=True)


if __name__ == "__main__":
    audit(sys.argv[1])
