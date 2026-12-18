"""Select contexts supported by the original held-out clean audit."""

from collections import defaultdict
from pathlib import Path

from ..camera_geometry_gate.qualify import read, sha, write
from .clean_validate import HERE, CAL

PATH = HERE/"eligibility.json"


def freeze():
    source=HERE/"clean_verified.json"
    proof=read(source)
    assert proof["heldout_episodes"]==70 and proof["calibration"]==sha(CAL)
    assert proof["plus_training_inputs"]==proof["rollouts"]==0
    groups=defaultdict(list)
    for p,h in proof["sources"].items():
        assert sha(Path(p))==h
        for row in read(Path(p))["rows"]:
            for e in row["events"]:
                groups[f"{row['task']}/{e['role']}"].append((row["episode"],e["would_abort"]))
    stats={k:dict(episodes=len({e for e,_ in rows}),checks=len(rows),interruptions=sum(a for _,a in rows))
           for k,rows in sorted(groups.items())}
    eligible=[k for k,r in stats.items() if r["episodes"]>=5 and r["interruptions"]==0]
    write(PATH,dict(source=sha(source),calibration=sha(CAL),decisions=stats,eligible=eligible,plus_inputs=0))
    print(len(eligible),"qualified contexts from",len(stats),"tested",flush=True)


if __name__=="__main__":
    freeze()
