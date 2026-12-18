"""Compare first real commands between stereo and native on identical scored starts."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v227_clean_metric_geometry.depth import read
from v294_stereo_action_reader import development as stereo

BASE=Path(__file__).resolve().parent


def run(source):
    report=read(source)
    anchor_path=stereo.pairing.ANCHOR
    native={r["case_id"]:r for r in read(anchor_path)["rows"]}
    rows=[]
    for r in report["rows"]:
        old=native[r["case"]]
        a,b=Path(old["candidate_video"]).parent,Path(r["metadata"]).parent
        assert old["candidate"]==r["native"] and old["suite"]==r["suite"]
        ref,actual={k:np.load(a/f"{k}.npy",allow_pickle=False) for k in ("actions","initial_sim_state")},{
            k:np.load(b/f"{k}.npy",allow_pickle=False) for k in ("actions","initial_sim_state")}
        np.testing.assert_array_equal(ref["initial_sim_state"],actual["initial_sim_state"])
        a,b=ref["actions"],actual["actions"]
        assert len(a)==old["candidate_steps"] and len(b)==r["steps"]
        assert a.shape[1]==b.shape[1]==7 and min(len(a),len(b))>=8
        diff=np.abs(b[:8]-a[:8])
        rows.append(dict(case=r["case"],suite=r["suite"],category=r["group"],native=r["native"],candidate=r["candidate"],
                         first8_xyz_rms=float(np.sqrt(np.mean(diff[:,:3]**2))),
                         first8_rotation_rms=float(np.sqrt(np.mean(diff[:,3:6]**2))),
                         first8_gripper_changed=bool(np.any(diff[:,6]))))
    groups=defaultdict(list)
    for row in rows:
        scope=(row["suite"],row["native"],row["candidate"])
        groups["/".join(map(str,scope))].append(row)
    summary={k:dict(n=len(r),xyz_rms_middle=float(np.median([x["first8_xyz_rms"] for x in r])),
                    rotation_rms_middle=float(np.median([x["first8_rotation_rms"] for x in r])),
                    gripper_cases=sum(x["first8_gripper_changed"] for x in r)) for k,r in groups.items()}
    dest=BASE/f"first_chunk_verified_{len(rows):03}.json"
    if not dest.is_file():
        write(dest,dict(utc=now(),source_sha256=sha(source),native_sha256=sha(anchor_path),same_initial_state=True,
                        action_chunk_steps=8,new_rollouts=0,summary=summary,rows=rows))
    print(dest,summary,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    run(parser.parse_args().source)
