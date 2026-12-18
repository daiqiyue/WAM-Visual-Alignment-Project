"""Inspect both archived task-8 clean starts for the common initialization and the 20k control."""
import csv
from pathlib import Path
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
ALIGN = HERE.parents[1]
ROOT = ALIGN.parent
STUDY = ALIGN/'teacher_mean_alignment'
OLD = ALIGN/'v504_two_pot_stages'
CASE_IDS = ('clean_t08_i07','clean_t08_i08')

def load(file):
    return json.loads(Path(file).read_bytes())

def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()

def freeze():
    manifest=load(HERE.parent/'research_manifest.json')['existing_fixed_experiment']
    dev=STUDY/'evaluations/mean_none/development'
    plan=load(dev/'plan.json')
    proof=load(dev/'verified_shard0.json')
    old=load(OLD/'plan.json')
    old_result=load(OLD/'verified.json')
    assert plan['identity_sha256']==proof['eval_plan_sha256'] and plan['point']['step']==30000
    assert plan['protocol']==old['protocol']==manifest['locked_development_protocol']
    assert old['identity_sha256']==old_result['plan']
    data={}; files=[dev/'plan.json',dev/'verified_shard0.json',OLD/'plan.json',OLD/'verified.json',
                    HERE/'replay.py',HERE/'CPU.sbatch',OLD/'replay.py',ALIGN/'v291_refresh_failure_physics/replay.py',ALIGN/'v149_background_contact_replay/replay.py']
    cases=[r for r in proof['rows'] if r['task_index']==8 and r['suite']=='clean']
    assert tuple(r['case_id'] for r in cases)==CASE_IDS
    for row in cases:
        cid=row['case_id'];entry=old['rows'][cid];parent=old_result['rows'][cid]['controls']['native']
        a=Path(entry['physical_records']['native']['path']);b=Path(row['metadata']).parent
        am=load(a/'metadata.json')
        assert am['checkpoint_sha256']==manifest['common_initialization']['receipt']['sha256']
        assert am['case_id']==cid and am['success']==parent['success'] and am['steps']==parent['steps']
        assert row['checkpoint_sha256']==plan['point']['receipt']['sha256'] and sha(b/'metadata.json')==row['metadata_sha256']
        assert sha(a/'actions.npy')==parent['action_sha256'] and sha(parent['trace'])==parent['trace_sha256']
        assert sha(b/'actions.npy')==row['executed_action_array_sha256']
        for name in ('canonical_start_guard.json','raw_initial_state_guard.json'):
            x,y=load(a/name),load(b/name)
            assert x['passed'] and y['passed']
            field='actual' if name.startswith('canonical') else 'canonical_float64_sha256'
            assert x[field]==y[field]
        files.extend([Path(entry['initial']),Path(entry['bddl']),Path(entry['case']['canonical_start_reference']),Path(parent['trace'])])
        for folder in (a,b):
            files.extend(folder/f for f in ('metadata.json','actions.npy','initial_sim_state.npy','canonical_start_guard.json','raw_initial_state_guard.json'))
        data[cid]=dict(entry={k:entry[k] for k in ('case','initial','bddl','target')},parent=parent,folder=str(b),steps=row['steps'],
                       success=bool(row['success']),action_sha256=row['executed_action_array_sha256'],video=row['video'])
    contract=dict(cases=data,source_hashes={str(f):sha(f) for f in files},new_policy_trials=0,new_training_updates=0,
        scope='Post-hoc clean task diagnosis. Both clean starts of the task with the only 20k baseline clean failure. Two new CPU physical action replays, two parent traces reused.')
    with (HERE/'plan.json').open('x') as f:json.dump(contract,f,indent=2)

def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['MUJOCO_GL']=='disable'
    p=load(HERE/'plan.json')
    assert tuple(p['cases'])==CASE_IDS and all(sha(path)==h for path,h in p['source_hashes'].items())
    from simulator_logging import prepare_simulator_logging
    from v291_refresh_failure_physics.replay import artifact,simulate
    from v504_two_pot_stages.replay import stages
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(ROOT/'phase1/vendor/LIBERO'))
    out=HERE/('CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    prepare_simulator_logging(out)
    results=[];sources={}
    for cid,item in p['cases'].items():
        parent=item['parent'];entry=item['entry'];folder=Path(item['folder'])
        record=artifact(folder,item['success'],item['steps'],item['action_sha256'],entry['case'])
        trace=out/(cid+'.json')
        event=simulate(entry,record,trace)
        assert event['same_recorded_outcome'] and event['initial_sim_max_delta']<1e-10
        for arm,file,steps,success in [('parent',Path(parent['trace']),parent['steps'],parent['success']),
                                       ('mean_none_20k',trace,item['steps'],item['success'])]:
            body=load(file);detail=stages(body)
            assert len(body['samples'])==steps+1 and all(x['final'] for x in detail['goal_predicates'])==success
            if arm=='parent':
                assert detail['pots']==parent['pots'] and detail['goal_predicates']==parent['goal_predicates']
            sources[f'{arm}/{cid}']=dict(path=str(file),sha256=sha(file),initial_sim_max_delta=event['initial_sim_max_delta'] if arm!='parent' else None)
            for goal in detail['goal_predicates'][:2]:
                pot=goal['predicate'][1]
                results.append(dict(arm=arm,case=cid,success=success,steps=steps,pot=pot,**detail['pots'][pot],
                                    first_on_stove=goal['first_true'],on_stove_at_end=goal['final'],
                                    stove_initial=body['samples'][0][-1][2],stove_final=body['samples'][-1][-1][2]))
    with (out/'stages.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0]);writer.writeheader();writer.writerows(results)
    with (out/'completed.json').open('x') as f:
        json.dump(dict(status='completed',job=os.environ['SLURM_JOB_ID'],plan_sha256=sha(HERE/'plan.json'),traces=sources,
            stages_sha256=sha(out/'stages.csv'),physical_replays=2,reused_parent_traces=2,new_policy_trials=0),f,indent=2)
    print((out/'stages.csv').read_text(),flush=True)

if __name__=='__main__':
    if sys.argv[1:] == ['freeze']:freeze()
    elif sys.argv[1:] == ['run']:run()
    else:raise SystemExit('Expected freeze or run')
