"""Independent validation census and bounded private archive for the wide readout."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
from statistics import mean
import tarfile
from tempfile import NamedTemporaryFile

from fit import ARMS,HERE,LOCK,MOVE,PREVIOUS,ROOT,digest,read,write


def matched(row):
    return tuple(row[k] for k in ("task","episode","frame","role"))


def verify():
    record=read(HERE/"verified.json")
    model=read(HERE/"weights.json")
    assert record["lock"]==model["lock"]==digest(LOCK)
    assert record["model"]==digest(HERE/"weights.json")
    assert record["new_policy_scores"]==record["plus_training_inputs"]==record["protected_cases_read"]==0
    original={matched(r):r for r in read(PREVIOUS/"verified.json")["rows"]}
    rows=record["rows"]
    assert len(rows)==151==len(original)==len({matched(r) for r in rows})
    assert len({r["episode"] for r in rows})==69
    delta=0.
    for row in rows:
        before=original[matched(row)]
        assert before["target"]==row["target"][:2] and before["current_observation"]==row["rgb"]
        assert abs(before["actual_motion_m"]-row["motion_m"])<=1e-12
        delta=max(delta,*(abs(100*math.dist(before[o],row["positions"][n][:2]))
                          for o,n in (("first","first"),("current","legacy_current"))))
        for arm in ARMS:
            assert abs(100*math.dist(row["target"][:2],row["positions"][arm][:2])-row["error_cm"][arm])<1e-10
        for arm,lower in (("narrow_fit","narrow_floor_cm"),("wide_fit","wide_floor_cm"),("adaptive","wide_floor_cm")):
            assert row["error_cm"][arm]+1e-9>=row[lower]
    assert delta<=1e-5
    subsets={"all":rows,"stationary":[r for r in rows if r["motion_m"]<MOVE],
             "moved":[r for r in rows if r["motion_m"]>=MOVE]}
    subsets["outside_old"]=[r for r in subsets["moved"] if r["narrow_floor_cm"]>0]
    assert len(subsets["moved"])==15 and len(subsets["outside_old"])==6
    for name,data in subsets.items():
        grouped=defaultdict(list)
        for row in data:
            grouped[row["episode"]].append(row)
        summary=record["scores"][name]
        assert (len(data),len(grouped))==(summary["rows"],summary["episodes"])
        for arm in ARMS:
            value=mean(mean(row["error_cm"][arm] for row in group) for group in grouped.values())
            within=sum(r["error_cm"][arm]<=3 for r in data)
            assert abs(value-summary["error_cm"][arm])<1e-12 and within==summary["within_3cm"][arm]
        assert sum(min(r["top_wide_xy_cm"])<=3 for r in data)==summary["top3_within_3cm"]
    receipt=dict(max_previous_head_difference_cm=delta,result=digest(HERE/"verified.json"),
                 count=len(rows),moved=len(subsets["moved"]),outside=len(subsets["outside_old"]))
    if not (HERE/"independent.json").is_file():
        write(HERE/"independent.json",receipt)
    else:
        assert read(HERE/"independent.json")==receipt
    print("Verified all 151 per-window errors, previous head, proposal recall, and episode weights",flush=True)


def publish():
    from research_week_20261204.joint_action_selection.preserve import CAP,TEAM,disk_use

    verify()
    material={name:(HERE/name).read_bytes() for name in
              ("weights.json","verified.json","lock.json","protocol.md","findings.md","independent.json")}
    with io.BytesIO() as buf:
        with tarfile.open(fileobj=buf,mode="w:xz") as tar:
            for name,data in sorted(material.items()):
                item=tarfile.TarInfo(name)
                item.size=len(data)
                item.mode=0o640
                tar.addfile(item,io.BytesIO(data))
        package=buf.getvalue()
    sha=hashlib.sha256(package).hexdigest()
    reserve=500_000_000
    target=TEAM/"assets/cosmos_visual_alignment/wide_relocalization_dec07"
    with (ROOT/"alignment/v107_action_key_main/storage.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        before=disk_use(TEAM)
        assert before+reserve+len(package)+131072<CAP
        target.mkdir(exist_ok=True)
        dest=target/"wide_search_evidence.tar.xz"
        if not dest.exists():
            with NamedTemporaryFile(dir=target,delete=False) as f:
                try:
                    f.write(package)
                    f.flush()
                    os.fsync(f.fileno())
                    os.chmod(f.name,0o640)
                    os.link(f.name,dest)
                finally:
                    Path(f.name).unlink(missing_ok=True)
        assert digest(dest)==sha
        with tarfile.open(dest,"r:xz") as tar:
            assert sorted(tar.getnames())==sorted(material)
            assert all(tar.extractfile(name).read()==data for name,data in material.items())
        after=disk_use(TEAM)
        assert after+reserve<CAP
        write(HERE/"shared_receipt.json",dict(before=before,after=after,reserve=reserve,target=str(dest),
                                             sha256=sha,members=sorted(material),archive_bytes=len(package)))
    print("Wide search archive verified privately",after,sha,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("verify","publish"))
    {"verify":verify,"publish":publish}[p.parse_args().mode]()
