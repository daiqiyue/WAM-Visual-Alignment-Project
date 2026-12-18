"""Audit paired precision, prepare a paper figure and archive the measured runs."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import hashlib
from math import dist
import os
from pathlib import Path
import shutil
from statistics import mean
import tarfile
from tempfile import NamedTemporaryFile

import numpy as np

from precision import HERE, LOCK, NAMES, wide


def check():
    result=wide.read(HERE/"precision_verified.json")
    first=wide.read(HERE/"verified.json")
    assert result["lock"]==wide.digest(LOCK) and result["weights"]==wide.digest(HERE/"precision_weights.json")
    assert all(result[k]==0 for k in ("plus_training_inputs","protected_cases_read","new_policy_scores"))
    truth={(r["task"],r["episode"],r["frame"],r["role"]):r for r in first["rows"]}
    rows=result["rows"]
    grouped=defaultdict(list)
    for r in rows:
        control=truth[r["task"],r["episode"],r["frame"],r["role"]]
        assert abs(r["errors_cm"]["location"]-control["errors_cm"]["location"])<1e-10
        grouped[r["task"],r["episode"]].append(r)
        for arm in NAMES.values():
            assert abs(r["errors_cm"][arm]-100*dist(r["predictions"][arm][:2],r["xy"]))<1e-10
        assert all(len(v)==len(r["angles"]) for v in r["close_probe_win"].values())
    assert len(rows)==151 and len(grouped)==69
    metric={}
    for arm in NAMES.values():
        clips=[[r["errors_cm"][arm] for r in group] for group in grouped.values()]
        verify=dict(mean_cm=mean(mean(x) for x in clips),**{
            f"within_{k}cm":mean(mean(e<=k for e in x) for x in clips) for k in (1,2,3)})
        assert all(abs(result["full"]["metrics"][arm][k]-v)<1e-10 for k,v in verify.items())
        local=[r["close_probe_win"][arm] for r in rows if r["angles"]]
        metric[arm]=dict(verification=verify,local_margin_wins=sum(sum(v) for v in local),
                         local_margin_probes=sum(map(len,local)))
    summary={}
    for baseline in ("location","far_rank"):
        by_task=defaultdict(list)
        for (task,ep),group in grouped.items():
            by_task[task].append(mean(int(r["errors_cm"]["near_rank"]<=2)-int(r["errors_cm"][baseline]<=2) for r in group))
        data=np.array([(sum(v),len(v)) for v in by_task.values()])
        rng=np.random.default_rng(1213)
        samples=data[rng.integers(0,len(data),size=(5000,len(data)))].sum(axis=1)
        summary[baseline]=np.quantile(samples[:,0]/samples[:,1],[.025,.975]).tolist()
    receipt=dict(source=wide.digest(HERE/"precision_verified.json"),metrics=metric,
                 interval_on_gain_at_2cm=summary,rows=len(rows),episodes=len(grouped))
    wide.write(HERE/"precision_independent.json",receipt)
    print(receipt,flush=True)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    precision=wide.read(HERE/"precision_verified.json")
    proof=wide.read(HERE/"precision_independent.json")
    assert proof["source"]==wide.digest(HERE/"precision_verified.json")
    rows=precision["rows"]
    grouped=defaultdict(list)
    for row in rows:
        grouped[row["episode"]].append(row)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(8.3,3.35),layout="constrained")
    captions={"location":"Spatial likelihood","far_rank":"4 cm contrast","near_rank":"1.5 cm contrast"}
    palette={"location":"#344B66","far_rank":"#C27B32","near_rank":"#087A69"}
    thresholds=np.linspace(0,4,161)
    for arm in captions:
        episode_curves=[]
        for group in grouped.values():
            errors=np.array([r["errors_cm"][arm] for r in group])
            episode_curves.append((errors[:,None]<=thresholds).mean(axis=0))
        measured=100*np.mean(episode_curves,axis=0)
        axes[0].plot(thresholds,measured,label=captions[arm],color=palette[arm],lw=2)
    axes[0].axvline(2,color="#BABFC5",ls="--",lw=1)
    axes[0].set(xlabel="Horizontal tolerance (cm)",ylabel="Within tolerance (%)",xlim=(0,4),ylim=(0,103),title="Clean localization  ·  69 episodes")
    axes[0].legend(frameon=False,loc="lower right",fontsize=8)
    means=precision["moved"]["metrics"]
    for row,arm in enumerate(captions):
        y=2-row
        value=means[arm]["mean_cm"]
        axes[1].barh(y,value,color=palette[arm],height=.52)
        axes[1].text(value+.035,y,f"{value:.2f}",ha="left",va="center",fontsize=9)
    axes[1].set(yticks=[2,1,0],yticklabels=list(captions.values()),xlim=(0,max(s["mean_cm"] for s in means.values())*1.2+.10),
                xlabel="Mean horizontal error (cm)",title="Naturally displaced  ·  14 episodes")
    fig.savefig(HERE/"localization_precision.pdf")
    fig.savefig(HERE/"localization_precision.png",dpi=200)
    plt.close(fig)


def archive_files(names,bundle_name,receipt_name):
    from research_week_20261204.joint_action_selection.preserve import CAP,TEAM,disk_use

    bundle=HERE/bundle_name
    hashes={name:wide.digest(HERE/name) for name in names}
    if not bundle.exists():
        with bundle.open("xb") as stream,tarfile.open(fileobj=stream,mode="w:xz") as saved:
            for name in names:
                saved.add(HERE/name,arcname=name,recursive=False)
    with tarfile.open(bundle,"r:xz") as contents:
        assert set(contents.getnames())==set(names)
        assert all(hashlib.sha256(contents.extractfile(name).read()).hexdigest()==hashes[name] for name in names)
    checksum=wide.digest(bundle)
    folder=TEAM/"assets/cosmos_visual_alignment/object_binding_dec13"
    destination=folder/bundle.name
    charge=((bundle.stat().st_size+4095)//4096)*4096+1_048_576
    with (wide.ROOT/"alignment/v107_action_key_main/storage.lock").open("a") as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX)
        before=disk_use(TEAM)
        assert before+charge<CAP,(before,charge)
        folder.mkdir(exist_ok=True)
        if not destination.exists():
            with NamedTemporaryFile(dir=folder,delete=False) as f:
                try:
                    with bundle.open("rb") as src:
                        shutil.copyfileobj(src,f)
                    f.flush()
                    os.fsync(f.fileno())
                    os.chmod(f.name,0o640)
                    os.link(f.name,destination)
                finally:
                    Path(f.name).unlink(missing_ok=True)
        assert wide.digest(destination)==checksum
        with tarfile.open(destination,"r:xz") as contents:
            assert set(contents.getnames())==set(names)
            for name in names:
                assert hashlib.sha256(contents.extractfile(name).read()).hexdigest()==hashes[name]
        after=disk_use(TEAM)
        assert after<CAP
        wide.write(HERE/receipt_name,dict(path=str(destination),sha256=checksum,before=before,after=after,
                                         cap=CAP,preflight_charge=charge,files=hashes))
    print("Verified private archive",after,destination,flush=True)


def archive():
    names=("lock.json","weights.json","verified.json","independent.json","precision_lock.json",
           "precision_weights.json","precision_verified.json","precision_independent.json","protocol.md",
           "precision_protocol.md","findings.md","localization_precision.pdf","fit-7732380.log","precision-7732429.log")
    archive_files(names,"location_supervision_evidence.tar.xz","shared_receipt.json")


def archive_transfer():
    names=("transfer_lock.json","transfer_lock_7732541.json","transfer_weights.json","transfer_verified.json",
           "transfer_independent.json","transfer_protocol.md","transfer_findings.md","transfer-7732541.log",
           "transfer-7732552.log","release_opportunity.json","release_protocol.md")
    archive_files(names,"task_transfer_evidence.tar.xz","transfer_shared_receipt.json")


def archive_release():
    outputs=("lock.json","protocol.md","findings.md","verified.json","per_case.csv")
    logs=tuple(f"replay-7732653_{slot}.log" for slot in range(5))
    rows=tuple(f"result-7732653_{slot}.json" for slot in range(5))
    # Geometry observations and logs are course assets. Source stays in personal scratch.
    names=tuple(f"xyz_oracle/{name}" for name in (*outputs,*logs,*rows))
    archive_files(names,"cup_release_height_evidence.tar.xz","release_shared_receipt.json")


if __name__=="__main__":
    p=ArgumentParser()
    commands={"check":check,"figure":figure,"archive":archive,
              "archive-transfer":archive_transfer,"archive-release":archive_release}
    p.add_argument("mode",choices=commands)
    commands[p.parse_args().mode]()
