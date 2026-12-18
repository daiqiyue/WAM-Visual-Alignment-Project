"""CPU terminal audit of raw action identities, split and timing for ten tasks."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'torch' not in sys.modules
    output=BASE/'evidence/summary.json';assert not output.exists()
    import numpy as np
    import pandas as pd
    plan_path=BASE/'evidence/plan.json';plan=json.loads(plan_path.read_text())
    sources={str(plan_path.relative_to(ROOT)):sha(plan_path),str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    tasks=[];all_rows=[];failures=[]
    for task in plan['tasks']:
        path=ROOT/plan['first_task_result'] if task['task_id']==0 else BASE/f'evidence/task{task["task_id"]:02d}_result.json'
        if not path.exists():
            failures.append(dict(task_id=task['task_id'],failure='missing_terminal_result'));continue
        report=json.loads(path.read_text());sources[str(path.relative_to(ROOT))]=sha(path)
        if not report['status'].startswith('completed_'):
            failures.append(dict(task_id=task['task_id'],failure=report['status']));continue
        expected={row['episode_index']:row for row in task['episodes']}
        seen=set()
        for row in report['rows']:
            episode=expected[row['episode_index']]
            assert row['episode_index'] not in seen and row['split']==episode['split'];seen.add(row['episode_index'])
            assert sha(row['arrays_path'])==row['arrays_sha256'] and sha(row['XML_path'])==row['XML_sha256']
            with np.load(row['arrays_path']) as values:
                states=values['raw_simulator_states'];joints=values['raw_joint_states'];raw_actions=values['raw_original_actions'];indices=values['converted_to_raw_action_indices']
                assert all(np.isfinite(a).all() for a in [states,joints,raw_actions])
                assert len(indices)==episode['length'] and np.all(np.diff(indices)>0)
                error=float(np.abs(states[1:,1:8]-joints[:-1]).max())
                assert row['fixed_pre_action_timing_pass']==(error<=1e-10)
                path=ROOT/'phase1/assets'/plan['repo_id_converted']/f'data/chunk-000/episode_{row["episode_index"]:06d}.parquet'
                actions=np.stack(pd.read_parquet(path,columns=['action'])['action'].to_numpy()).astype(np.float32)
                mapped=raw_actions[indices].astype(np.float32);mapped[:,6]=(1-mapped[:,6])/2
                action_error=float(np.abs(actions-mapped).max());assert action_error<=1e-6
            all_rows.append(dict(task_id=task['task_id'],instruction=task['instruction'],episode_index=row['episode_index'],
                                 split=row['split'],raw_demo=row['raw_demo'],converted_frames=row['converted_frames'],raw_frames=row['raw_frames'],
                                 action_mapping_max_abs_error=action_error,fixed_timing_max_abs_error=error,
                                 fixed_timing_pass=error<=1e-10,arrays_path=row['arrays_path'],arrays_sha256=row['arrays_sha256'],
                                 XML_path=row['XML_path'],XML_sha256=row['XML_sha256']))
        tasks.append(dict(task_id=task['task_id'],instruction=task['instruction'],status=report['status'],
                          converted_episodes=len(expected),cached_episodes=len(seen),
                          train_episodes=report['train_episodes'],validation_episodes=report['validation_episodes'],
                          all_fixed_timing_pass=report['all_fixed_timing_pass'],raw_bytes_transferred=report['raw_bytes_transferred'],job_id=report['job_id']))
    assert len({row['episode_index'] for row in all_rows})==len(all_rows)
    complete=len(tasks)==10 and len(all_rows)==379 and all(row['fixed_timing_pass'] for row in all_rows)
    result=dict(status='completed_all10_data_qualification' if complete else 'incomplete_or_failed_data_qualification',
                checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),CPU_job_id=os.environ.get('SLURM_JOB_ID'),
                plan_sha256=plan['identity_sha256'],tasks=tasks,failures=failures,
                cached_episodes=len(all_rows),train_episodes=sum(r['split']=='train' for r in all_rows),
                validation_episodes=sum(r['split']=='validation' for r in all_rows),raw_state_frames=sum(r['raw_frames'] for r in all_rows),
                converted_frames=sum(r['converted_frames'] for r in all_rows),
                raw_bytes_transferred=sum(t['raw_bytes_transferred'] for t in tasks),
                actions_rechecked_against_converted_parquet=True,split_overlap=False,
                new_training_updates=0,new_rollouts=0,GPU_seconds=0,admitted_to_training=False,
                original_LeRobot_RGB_or_proprio_join_verified=False,rows=all_rows,source_sha256=sources,
                scope='All eligible raw state/action identities with original split. Native paired-render fidelity and action/proprio contracts remain required. This does not fix the failed original LeRobot RGB join.')
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows','source_sha256']},indent=2))
    if not complete:raise SystemExit(2)


if __name__=='__main__':main()
