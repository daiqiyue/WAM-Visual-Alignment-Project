"""Register matched coverage strata before new placement-policy rollouts."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from v33.common import now, digest, sha, write
from v227_clean_metric_geometry.depth import read
from v278_registered_placement_readout import readout

BASE = Path(__file__).resolve().parent
PLAN = BASE/"coverage_analysis_plan.json"


def prepare():
    assert not PLAN.exists()
    archive=BASE.parent/"v259_gallery_attention/development/plan.json"
    anchor=read(archive)
    targets=read(readout.TARGETS)
    proof={split:Counter(r["window"]["task_index"] for r in targets["rows"] if r["window"]["split"]==split)
           for split in ("train","validation")}
    mapping={int(k):v for k,v in anchor["eval_to_training_task_index"].items()}
    assert set(mapping)==set(mapping.values())==set(range(10))
    tags={str(k):dict(training_task=v, train_targets=proof["train"][v], heldout_targets=proof["validation"][v])
          for k,v in mapping.items()}
    p=dict(utc=now(), protocol=anchor["protocol"], cases=anchor["cases"], known_from_training_only=True,
           rule="Primary comparison is all cases. Descriptively break down by task and any vs no task-specific training label.",
           task_coverage=tags, sources={str(f):sha(f) for f in (archive,readout.TARGETS,Path(__file__))})
    p["identity_sha256"]=digest(p)
    write(PLAN,p)
    print(tags,flush=True)


def compare():
    path=BASE/"development/matched_results.json"
    assert path.exists()
    y,p=map(read,(path,PLAN))
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items())
    assert y["protocol"]==p["protocol"] and [r["case_id"] for r in y["rows"]]==p["cases"]
    tags={int(k):v for k,v in p["task_coverage"].items()}
    rows=y["rows"]

    def scores(group, reference):
        return dict(trials=len(group),candidate=sum(r["candidate"] for r in group),baseline=sum(r[reference] for r in group),
                  gains=sum(r["candidate"]>r[reference] for r in group),regressions=sum(r["candidate"]<r[reference] for r in group))

    tables={}
    for title,f in (
            ("All tasks",lambda t:True),
            ("Training targets available",lambda t:bool(tags[t]["train_targets"])),
            ("No training targets",lambda t:not tags[t]["train_targets"]),
            *((f"Task {i}",lambda t,i=i:t==i) for i in range(10))):
        relevant=[r for r in rows if f(r["task_index"])]
        tables[title]={name:{ref:scores([r for r in relevant if name in (r["suite"],r["category"])],ref)
                      for ref in ("matched","v184")} for name in ("Clean","plus","Light Conditions","Background Textures","Sensor Noise")}
    write(BASE/"development/coverage_scores.json",dict(utc=now(),source=sha(path),plan=p["identity_sha256"],tables=tables))
    print("COVERAGE_RESULTS",len(rows),len(tables),flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("prepare","compare"))
    prepare() if a.parse_args().stage=="prepare" else compare()
