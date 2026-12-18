"""Audit exactly those development cases with completed shard proofs in both arms."""
from collections import Counter
from pathlib import Path
import subprocess

from v33.common import now, sha, write
from v227_clean_metric_geometry.depth import read

BASE=Path(__file__).resolve().parent/"development"
ARMS=("matched_native","stereo_distillation")
KEYS=("case_id","suite","category","task_index","init_state_id","policy_seed","protocol_sha256")


def run():
    registry,dispatch=(read(BASE/f) for f in ("registry.json","dispatch.json"))
    proofs,sources={},{}
    for arm in ARMS:
        folder=BASE/arm
        plan=read(folder/"plan.json")
        assert plan["identity_sha256"]==registry["arms"][arm]["identity_sha256"]
        proofs[arm]={}
        for path in sorted(folder.glob("verified_shard*.json")):
            report=read(path)
            job=report["job"]
            done=subprocess.check_output(["sacct","-X","-n","-P","-j",job,"-o","JobID,State,ExitCode"],text=True).strip()
            assert done==f"{job}|COMPLETED|0:0"
            shard=int(path.stem.removeprefix("verified_shard"))
            assert report["eval_plan_sha256"]==plan["identity_sha256"]
            assert job==dispatch["arms"][arm]["jobs"][str(shard)]
            assert [r["case_id"] for r in report["rows"]]==plan["cases"][20*shard:20*(shard+1)]
            assert all(r["checkpoint_sha256"]==plan["point"]["receipt"]["sha256"] for r in report["rows"])
            records={r["case_id"]:r for r in report["rows"]}
            assert not records.keys()&proofs[arm].keys()
            proofs[arm].update(records)
            sources[str(path)]=sha(path)
    order=[case for case in plan["cases"] if all(case in data for data in proofs.values())]
    rows=[]
    for case in order:
        a,b=(proofs[arm][case] for arm in ARMS)
        assert all(a[k]==b[k] for k in KEYS)
        rows.append(dict({k:a[k] for k in KEYS},matched_native=bool(a["success"]),stereo_distillation=bool(b["success"])))
    metrics={}
    for label in ("Clean","OOD","Light Conditions","Background Textures","Sensor Noise"):
        group=[r for r in rows if r["category"]==label or (label=="OOD" and r["suite"]=="plus")]
        if group:
            flips=Counter((r[ARMS[0]],r[ARMS[1]]) for r in group)
            metrics[label]=dict(cases=len(group),matched=sum(r[ARMS[0]] for r in group),candidate=sum(r[ARMS[1]] for r in group),
                                improved=flips[0,1],regressed=flips[1,0])
    out=BASE/f"verified_same_cases_{len(rows):03}.json"
    if out.exists():
        prior=read(out)
        assert prior["metrics"]==metrics and prior["rows"]==rows
    else:
        write(out,dict(utc=now(),independently_scored=True,source_sha256=sources,
            complete=len(rows)==140,metrics=metrics,rows=rows))
    print(out,metrics,flush=True)


if __name__=="__main__":
    run()
