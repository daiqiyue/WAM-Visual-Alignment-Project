"""Compare the first eight archived commands at independently matched clean starts."""
from collections import Counter
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from v33.common import now, sha, write


BASE = Path(__file__).resolve().parent/"development"
ARMS = ("matched_native","stereo_distillation")


def read(path):
    return json.loads(path.read_text())


def main():
    sources = [BASE/a/"verified_shard0.json" for a in ARMS]
    pair = [read(p) for p in sources]
    jobs = check_output(["sacct","-X","-n","-P","-j",",".join(p["job"] for p in pair),
                         "-o","JobID,State,ExitCode"],text=True)
    assert set(jobs.splitlines()) == {f'{p["job"]}|COMPLETED|0:0' for p in pair}
    assert all(len(p["rows"]) == 20 for p in pair)
    rows = []
    for first,second in zip(*(p["rows"] for p in pair),strict=True):
        assert all(first[k] == second[k] for k in ("case_id","suite","task_index","init_state_id",
                                                  "policy_seed","protocol_sha256"))
        data = []
        for r in (first,second):
            folder = Path(r["metadata"]).parent
            action = folder/"actions.npy"
            assert sha(action) == r["executed_action_array_sha256"]
            assert sha(folder/"metadata.json") == r["metadata_sha256"]
            q = np.load(action,allow_pickle=False)
            assert q.shape == (r["steps"],7) and r["steps"] >= 8
            data.append((q[:8],np.load(folder/"initial_sim_state.npy",allow_pickle=False)))
        np.testing.assert_array_equal(data[0][1],data[1][1])
        diff = data[1][0]-data[0][0]
        rows.append(dict(case_id=first["case_id"],success={a:r["success"] for a,r in zip(ARMS,(first,second),strict=True)},
                         xyz_rms=float(np.sqrt(np.square(diff[:,:3]).mean())),
                         rotation_rms=float(np.sqrt(np.square(diff[:,3:6]).mean())),
                         gripper_changed=bool(np.any(diff[:,6])), first_chunk_changed=bool(np.any(diff))))
    changes = Counter((r["success"][ARMS[0]],r["success"][ARMS[1]]) for r in rows)
    result = dict(utc=now(), source_sha256={str(p):sha(p) for p in sources}, same_initial_state=True, n=len(rows),
                  successes={a:sum(r["success"][a] for r in rows) for a in ARMS},
                  gains=changes[0,1], regressions=changes[1,0], changed=sum(r["first_chunk_changed"] for r in rows),
                  xyz_rms_median=float(np.median([r["xyz_rms"] for r in rows])),
                  rotation_rms_median=float(np.median([r["rotation_rms"] for r in rows])),
                  gripper_changed_cases=sum(r["gripper_changed"] for r in rows),rows=rows)
    write(BASE/"clean_commands.json",result)
    print({k:v for k,v in result.items() if k not in ("rows","source_sha256")},flush=True)


if __name__ == "__main__":
    main()
