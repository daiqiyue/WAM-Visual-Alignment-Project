"""Read existing executed actions; separate equal-prefix from total-duration counts."""
from pathlib import Path
import csv
import json
import numpy as np
from v33.common import now,sha,write

BASE=Path(__file__).resolve().parent


def main():
    plan=json.loads((BASE/'plan.json').read_text());output=BASE/'results';rows=[]
    for pair in plan['pairs']:
        for arm in ['warm_reference','scratch_baseline']:
            source=pair[arm];assert sha(source['actions'])==source['actions_sha256']
            actions=np.load(source['actions']);assert len(actions)>=200
            for length in [100,200,len(actions)]:
                gripper=actions[:length,6]
                assert set(np.unique(gripper))<=set([-1.,1.])
                switch=np.flatnonzero(np.diff(gripper)!=0)+1
                rows.append(dict(task_index=pair['task_index'],arm=arm,success=json.loads(Path(source['metadata']).read_text())['success'],
                    scope='full' if length==len(actions) else f'first{length}',steps=length,
                    gripper_switches=len(switch),switches_per100steps=100*len(switch)/length,
                    within_chunk_switches=int(np.count_nonzero(switch%8)),boundary_switches=int(np.count_nonzero(switch%8==0))))
    with (output/'gripper_switches.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summaries=[]
    for scope in ['first100','first200','full']:
        for arm in ['warm_reference','scratch_baseline']:
            selected=[r for r in rows if r['scope']==scope and r['arm']==arm]
            assert len(selected)==10
            summaries.append(dict(arm=arm,scope=scope,tasks=10,total_steps=sum(r['steps'] for r in selected),
                total_gripper_switches=sum(r['gripper_switches'] for r in selected),
                median_switches_per100steps=float(np.median([r['switches_per100steps'] for r in selected])),
                within_chunk_switches=sum(r['within_chunk_switches'] for r in selected),
                boundary_switches=sum(r['boundary_switches'] for r in selected)))
    write(output/'gripper_summary.json',dict(status='completed',utc=now(),source_script_sha256=sha(__file__),summaries=summaries,
        raw_pre_threshold_gripper_confidence='unavailable in these saved artifacts',
        interpretation='Post-hoc diagnostic, executed binary commands only. Equal elapsed prefixes still have different states. Switching is not proof of a normalization bug, action-noise cause, or causal failure; some successful runs also switch often.',new_rollouts=0,new_training_updates=0))
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
