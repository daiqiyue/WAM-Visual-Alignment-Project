"""Check the negative-sampling replicas and archive their exact weights."""

from argparse import ArgumentParser
import fcntl
import hashlib
import io
import json
import math
import os
import tarfile
from tempfile import NamedTemporaryFile

from fit import ARMS,HERE,LOCK,ROOT,digest,read,write

SEEDS=(72613,72614,72615)


def check():
    base=(HERE/"fit.py").read_text()
    reference=read(HERE/"verified.json")
    index={tuple(r[k] for k in ("task","episode","frame","role")):r for r in reference["rows"]}
    primary=read(LOCK)
    coverage={}
    for seed in SEEDS:
        folder=HERE if seed==SEEDS[0] else HERE/f"replica_{seed}"
        source=(folder/"fit.py").read_text()
        expected=base.replace("np.random.default_rng(72613)",f"np.random.default_rng({seed})")
        assert source==expected
        r=read(folder/"verified.json")
        assert r["plus_training_inputs"]==r["new_policy_scores"]==r["protected_cases_read"]==0
        assert r["model"]==digest(folder/"weights.json") and r["lock"]==digest(folder/"lock.json")
        current=read(folder/"lock.json")
        assert (current["bounds"],current["early"],current["late"])==(
            primary["bounds"],primary["early"],primary["late"])
        assert all(digest(path)==h for path,h in current["sources"].items())
        assert len(r["rows"])==151 and len({v["episode"] for v in r["rows"]})==69
        for row in r["rows"]:
            past=index[tuple(row[k] for k in ("task","episode","frame","role"))]
            assert all(row[k]==past[k] for k in ("rgb","target","motion_m","narrow_floor_cm","wide_floor_cm"))
            for arm in ARMS:
                assert abs(100*math.dist(row["target"][:2],row["positions"][arm][:2])-row["error_cm"][arm])<1e-10
        coverage[str(seed)]=dict(job=r["job"],advanced=r["advanced"],scores=r["scores"],
                                 checkpoint=r["model"],verified=digest(folder/"verified.json"))
    out=dict(primary_seed=SEEDS[0],primary_selection_unchanged=True,replicas=coverage,plus_training_inputs=0,
             evidence_type="Negative-sampling replicas of the readout. Not new policy rollouts or training data splits.")
    path=HERE/"replicas_verified.json"
    if path.exists():
        assert read(path)==out
    else:
        write(path,out)
    for seed,v in coverage.items():
        print(seed,v["advanced"],v["scores"]["moved"]["error_cm"]["wide_fit"],
              v["scores"]["stationary"]["error_cm"]["adaptive"],flush=True)


def publish():
    from research_week_20261204.joint_action_selection.preserve import CAP,TEAM,disk_use

    check()
    files={f"replica_{s}/{n}":(HERE/f"replica_{s}"/n).read_bytes()
           for s in SEEDS[1:] for n in ("weights.json","verified.json","lock.json")}
    files.update({n:(HERE/n).read_bytes() for n in ("replicas_verified.json","replica_findings.md")})
    with io.BytesIO() as buffer:
        with tarfile.open(fileobj=buffer,mode="w:xz") as archive:
            for name,data in sorted(files.items()):
                member=tarfile.TarInfo(name)
                member.size=len(data); member.mode=0o640
                archive.addfile(member,io.BytesIO(data))
        package=buffer.getvalue()
    checksum=hashlib.sha256(package).hexdigest()
    target=TEAM/"assets/cosmos_visual_alignment/wide_relocalization_dec07"/"seed_replicas.tar.xz"
    assert target.parent.is_dir()
    reserve=500_000_000
    with (ROOT/"alignment/v107_action_key_main/storage.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        before=disk_use(TEAM)
        assert before+len(package)+reserve+131072<CAP
        if not target.exists():
            with NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
                try:
                    tmp.write(package)
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    os.chmod(tmp.name,0o640)
                    os.link(tmp.name,target)
                finally:
                    os.unlink(tmp.name)
        assert digest(target)==checksum
        with tarfile.open(target,"r:xz") as saved:
            assert set(saved.getnames())==set(files)
            assert all(saved.extractfile(n).read()==value for n,value in files.items())
        after=disk_use(TEAM)
        assert after+reserve<CAP
        write(HERE/"replica_shared_receipt.json",dict(path=str(target),before=before,after=after,
                   bytes=len(package),sha256=checksum,reserve=reserve,members=sorted(files)))
    print("Replica weights archiving verified privately",after,checksum,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("check","publish"))
    {"check":check,"publish":publish}[p.parse_args().mode]()
