"""Pinned raw-state/action identity qualification, preserving the LIBERO10 split.

New paired renders, if later admitted, are a separate data domain. This code
does not claim equivalence to existing LeRobot RGB/proprio or train a policy.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import urllib.error

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
PLAN = BASE / 'evidence/plan.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def prepare():
    assert not PLAN.exists(), 'Preserve prior protocol'
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    tree_path = ROOT / 'alignment/v10/data_audit/assets/official_libero10_tree.json'
    split_path = ROOT / 'dataset_split_v3.json'
    storage_path = ROOT / 'alignment/v6/storage.json'
    first_path = ROOT / 'alignment/background_pair_probe/evidence/state_cache_result.json'
    tree = json.loads(tree_path.read_text()); split = json.loads(split_path.read_text())
    storage = json.loads(storage_path.read_text()); first = json.loads(first_path.read_text())
    assert first['status'] == 'completed_first_task_state_cache' and first['all_fixed_timing_pass']
    tasks = []
    sources = [Path(__file__), BASE/'cache.sbatch', tree_path, split_path, storage_path, first_path,
               ROOT/'alignment/background_pair_probe/map_train_demos.py', ROOT/'alignment/v10/data_audit/raw_schema.py']
    for index, file in enumerate(sorted(tree['files'], key=lambda r:r['path'])):
        name = Path(file['path']).stem.removesuffix('_demo')
        instruction = re.sub(r'^[A-Z_]+_SCENE[0-9]+_', '', name).replace('_', ' ')
        episodes = sorted([row for row in split['episodes'] if row['instruction'] == instruction], key=lambda r:r['episode_index'])
        assert episodes, instruction
        for row in episodes:
            sources.append(ROOT/'phase1/assets'/split['repo_id']/f'data/chunk-000/episode_{row["episode_index"]:06d}.parquet')
        tasks.append(dict(task_id=index, raw_file=file['path'], declared_bytes=file['size'], instruction=instruction,
                          episodes=episodes, already_cached=index==0))
    assert len(tasks)==10 and sum(len(row['episodes']) for row in tasks)==379
    assert tasks[0]['instruction']==json.loads((ROOT/'alignment/background_pair_probe/evidence/first_task_action_identity_mapping.json').read_text())['task_instruction']
    plan = dict(status='planned_CPU_data_qualification', created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                revision=tree['revision'], repo='yifengzhu-hf/LIBERO-datasets', repo_id_converted=split['repo_id'],
                tasks=tasks, first_task_result=str(first_path.relative_to(ROOT)),
                asset_root=str(Path(storage['assets_root'])/'data_provenance/background_paired_states_20261108'),
                task_indices_to_fetch=list(range(1,10)), max_concurrent_CPU_jobs=3, per_file_transfer_cap_bytes=64*1024**2,
                qualification='Unique exact action subsequence after gripper conversion; exclude unknown, duplicate or ambiguous raw demos. Retain original episode split.',
                fixed_timing_test='raw obs joint_states[t] == states[t+1,1:8], absolute tolerance1e-10; do not optimize offset',
                original_LeRobot_RGB_or_proprio_join_claimed=False, admitted_to_policy_training=False,
                new_training_updates=0, new_rollouts=0, GPU_requested=False,
                sources={str(p.relative_to(ROOT)):sha(p) for p in sources})
    plan['identity_sha256']=digest(plan)
    PLAN.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(status=plan['status'],identity_sha256=plan['identity_sha256'],new_CPU_tasks=9,converted_episodes=379)))


def fetch(task_id):
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'torch' not in sys.modules
    plan=json.loads(PLAN.read_text())
    assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    assert task_id in plan['task_indices_to_fetch']
    task=plan['tasks'][task_id]
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    target=BASE/f'evidence/task{task_id:02d}_result.json';assert not target.exists()
    import numpy as np
    import pandas as pd
    import h5py
    from v10.data_audit import raw_schema
    from background_pair_probe.map_train_demos import match
    raw_schema.LIMIT=plan['per_file_transfer_cap_bytes']
    output=Path(plan['asset_root'])/f'task{task_id:02d}_attempt0';output.mkdir(parents=True,exist_ok=False)
    result=dict(status='running',task_id=task_id,task_instruction=task['instruction'],raw_path=task['raw_file'],
                job_id=os.environ['SLURM_JOB_ID'],array_job_id=os.environ.get('SLURM_ARRAY_JOB_ID'),plan_sha256=plan['identity_sha256'],
                started_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),asset_dir=str(output),
                original_converted_episodes=len(task['episodes']),matches=[],rows=[],
                original_LeRobot_RGB_or_proprio_join_verified=False,admitted_to_training=False,
                new_training_updates=0,new_rollouts=0,GPU_seconds=0,raw_images_downloaded=False)
    remote=raw_schema.Ranges(f'https://huggingface.co/datasets/{plan["repo"]}/resolve/{plan["revision"]}/{task["raw_file"]}',task['declared_bytes'])
    failed=False;stage='open_HDF5';demo_name=None
    try:
        with h5py.File(remote,'r') as file:
            data=file['data'];raw={}
            for demo_name in sorted(data.keys()):
                raw[demo_name]=data[demo_name]['actions'][:]
            np.savez_compressed(output/'raw_actions_all_demos.npz',**raw)
            transformed={}
            for name,actions in raw.items():
                a=actions.astype(np.float32);a[:,6]=(1-a[:,6])/2;transformed[name]=a
            stage='action_identity_matching';owners={name:[] for name in raw}
            for episode in task['episodes']:
                path=ROOT/'phase1/assets'/plan['repo_id_converted']/f'data/chunk-000/episode_{episode["episode_index"]:06d}.parquet'
                table=pd.read_parquet(path,columns=['action']);actions=np.stack(table['action'].to_numpy()).astype(np.float32)
                assert actions.shape==(episode['length'],7)
                candidates=[]
                for name,source in transformed.items():
                    indices=match(actions,source)
                    if indices is not None:
                        candidates.append(dict(raw_demo=name,raw_action_indices=indices.tolist(),max_abs_error=float(np.max(np.abs(actions-source[indices])))))
                row=dict(episode_index=episode['episode_index'],split=episode['split'],converted_frames=episode['length'],
                         unique_match=len(candidates)==1,candidates=candidates)
                result['matches'].append(row)
                if len(candidates)==1:owners[candidates[0]['raw_demo']].append(row)
            eligible=[rows[0] for name,rows in owners.items() if len(rows)==1]
            eligible.sort(key=lambda r:(r['split'],r['episode_index']))
            assert eligible
            stage='state_joint_XML_cache'
            for row in eligible:
                candidate=row['candidates'][0];demo_name=candidate['raw_demo'];demo=data[demo_name]
                states=demo['states'][:];joints=demo['obs/joint_states'][:];actions=raw[demo_name]
                assert len(states)==len(actions)==len(joints) and joints.shape[1]==7 and states.shape[1]>=24
                assert all(np.isfinite(a).all() for a in [states,joints,actions])
                indices=np.asarray(candidate['raw_action_indices'],dtype=np.int64)
                assert len(indices)==row['converted_frames'] and np.all(np.diff(indices)>0) and indices[-1]<len(actions)
                timing=[]
                for lag in [-1,0,1]:
                    t=np.arange(len(joints));t=t[(t+lag>=0)&(t+lag<len(states))]
                    delta=states[t+lag,1:8]-joints[t]
                    timing.append(dict(raw_state_offset_from_raw_obs=lag,compared_frames=len(t),RMS=float(np.sqrt(np.mean(delta**2))),max_abs_error=float(np.abs(delta).max())))
                xml=demo.attrs['model_file'];xml=xml.decode() if isinstance(xml,bytes) else xml
                directory=output/row['split']/f'episode_{row["episode_index"]:06d}_{demo_name}';directory.mkdir(parents=True,exist_ok=False)
                array_path=directory/'arrays.npz';xml_path=directory/'model.xml'
                np.savez_compressed(array_path,raw_original_actions=actions,raw_simulator_states=states,raw_joint_states=joints,
                                    converted_to_raw_action_indices=indices)
                xml_path.write_text(xml)
                item=dict(episode_index=row['episode_index'],split=row['split'],raw_demo=demo_name,raw_frames=len(states),
                          converted_frames=row['converted_frames'],state_width=states.shape[1],timing=timing,
                          fixed_pre_action_timing_pass=timing[2]['max_abs_error']<=1e-10,
                          arrays_path=str(array_path),arrays_sha256=sha(array_path),XML_path=str(xml_path),XML_sha256=sha(xml_path))
                result['rows'].append(item)
                (output/'progress.json').write_text(json.dumps(result,indent=2)+'\n')
                print(json.dumps({k:item[k] for k in ['episode_index','split','raw_demo','fixed_pre_action_timing_pass']}),flush=True)
            result.update(status='completed_task_action_identity_and_state_cache',raw_demonstrations=len(raw),
                          unique_converted_matches=sum(r['unique_match'] for r in result['matches']),
                          train_episodes=sum(r['split']=='train' for r in result['rows']),validation_episodes=sum(r['split']=='validation' for r in result['rows']),
                          all_fixed_timing_pass=all(r['fixed_pre_action_timing_pass'] for r in result['rows']),
                          cached_state_frames=sum(r['raw_frames'] for r in result['rows']),
                          excluded_raw_demos=[name for name,rows in owners.items() if len(rows)!=1],
                          all_converted_episodes_eligible=len(result['rows'])==len(task['episodes']),split_overlap=False)
    except Exception as error:
        failed=True
        result.update(status='failed_task_data_cache',stage=stage,last_raw_demo=demo_name,error_type=type(error).__name__,
                      HTTP_status=error.code if isinstance(error,urllib.error.HTTPError) else None)
    finally:
        result.update(finished_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),raw_bytes_transferred=remote.transferred,
                      HTTP_range_requests=remote.requests,torch_imported='torch' in sys.modules,simulator_initialized=False,
                      scope='Data qualification only. New-render data would require native fidelity, correct action/proprio contracts and a matched data-regime control before policy training.')
        target.write_text(json.dumps(result,indent=2)+'\n');(output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ['matches','rows']}),flush=True)
    if failed:raise SystemExit(2)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--task',type=int);args=parser.parse_args()
    prepare() if args.prepare else fetch(args.task)
