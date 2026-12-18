"""Compare where the two-pot task fails in already executed sensor rollouts."""

from argparse import ArgumentParser
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np

from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
PROTOCOL = BASE.parent/'v110_key_selected_evaluation/evaluation_protocol.json'
NATIVE = BASE.parent/'v184_query_free_wrist_policy/development/summary.json'
REGIONAL = BASE.parent/'v208_query_free_background_mechanics/verified_mechanics.json'
VENDOR = ROOT/'phase1/vendor/LIBERO'
TASK = 8


def read(path):
    return json.loads(Path(path).read_text())


def freeze(stall, early, reuse_clean):
    assert not PLAN.exists()
    protocol = read(PROTOCOL)
    native = {r['case_id']:r for r in read(NATIVE)['rows'] if r['arm']=='query_free_wrist_alignment'}
    optional = {'future_stall':{r['case_id']:r for r in read(stall)['rows']},
                'early_switch':{r['case']:r for r in read(early)['rows']}}
    cases = [c for c in protocol['cases'] if c['task_index']==TASK and c['category'] in ('Clean','Sensor Noise')]
    assert sum(c['suite']=='plus' for c in cases)==4 and len(cases)==6
    archived_first = {r['clean']:r['first_moved_object_in_clean_reference'] for r in read(REGIONAL)['rows'] if r['task']==TASK}
    sources = {PROTOCOL,NATIVE,REGIONAL,Path(stall),Path(early),Path(__file__),BASE/'REPLAY.sbatch',BASE/'AUDIT.sbatch',
               BASE.parent/'v291_refresh_failure_physics/replay.py', BASE.parent/'v149_background_contact_replay/replay.py'}
    rows = {}
    for c in cases:
        cid = c['case_id']
        source = native[cid]
        records = dict(native=source['metadata'])
        expected = dict(native=source['executed_action_array_sha256'])
        if c['suite']=='plus':
            delayed, earlier = (optional[arm][cid] for arm in ('future_stall','early_switch'))
            records.update(future_stall=delayed['metadata'],early_switch=str(Path(earlier['video']).with_name('metadata.json')))
            expected.update(future_stall=delayed['action_sha256'],early_switch=earlier['actual_action_sha256'])
        receipts, reused = {}, {}
        hashes = {}
        for arm, path in records.items():
            metadata = Path(path)
            folder = metadata.parent
            action_sha = sha(folder/'actions.npy')
            assert action_sha==expected[arm]
            item = read(metadata)
            assert item['status']=='completed' and not item['exceptions'] and item['case_id']==cid
            sources.update(folder/x for x in ('actions.npy','metadata.json','initial_sim_state.npy','canonical_start_guard.json',
                                              'raw_initial_state_guard.json'))
            if action_sha in hashes:
                original = receipts[hashes[action_sha]]
                assert item['steps']==original['steps'] and item['success'] is original['success']
                reused[arm] = hashes[action_sha]
            else:
                hashes[action_sha] = arm
                receipts[arm] = dict(path=str(folder),action_sha256=action_sha,success=item['success'],steps=item['steps'])
        vendor = VENDOR/'libero/libero'
        task = c['spec']['base_task_name']
        bddl = vendor/'bddl_files/libero_10'/f'{task}.bddl'
        initial = vendor/'init_files/libero_10'/f'{task}.pruned_init'
        sources.update((bddl,initial,Path(c['canonical_start_reference'])))
        idx = c['spec']['init_state_id']
        rows[cid] = dict(case=c,bddl=str(bddl),initial=str(initial),target=archived_first[f'clean_t08_i{idx:02}'],
                         physical_records=receipts,identical_commands=reused)
    assert sum(len(r['physical_records']) for r in rows.values())==8
    saved_clean = {}
    for index,job in zip((7,8),reuse_clean,strict=True):
        case = f'clean_t08_i{index:02}'
        trace = BASE/f'CPU_{job}_i{index:02}'/f'{case}_native.json'
        failure_log = BASE/f'replay-{job}.log'
        body = read(trace)
        assert len(body['samples'])==rows[case]['physical_records']['native']['steps']+1
        assert all(g['final'] for g in stages(body)['goal_predicates'])
        assert "assert len(pots)==2 and len(body['goals'])==2" in failure_log.read_text()
        sources.update((trace,failure_log))
        saved_clean[case] = str(trace)
    plan = dict(rows=rows,protocol=protocol['identity_sha256'],optimizer_updates=0,new_policy_scores=0,saved_clean=saved_clean,
                selection='All four sensor cases and both clean starts of the two-pot task. Both new locked policies and native on sensor.',
                sources={str(f):sha(f) for f in sorted(sources)})
    plan['identity_sha256'] = digest(plan)
    write(PLAN,plan)
    print('TWO_POT_STAGES_LOCKED',plan['identity_sha256'],flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in plan['sources'].items())
    return plan


def first(mask):
    positions = np.flatnonzero(mask)
    return int(positions[0]) if len(positions) else None


def stages(body):
    pots = [k for k,movable in enumerate(body['movable']) if movable]
    assert {body['subjects'][k] for k in pots}=={'moka_pot_1','moka_pot_2'}
    assert body['goals']==[['on','moka_pot_1','flat_stove_1_cook_region'],
                           ['on','moka_pot_2','flat_stove_1_cook_region'],['turnon','flat_stove_1']]
    output = {}
    for index in pots:
        traces = body['samples']
        bits = np.asarray([s[1][index] for s in traces])
        pos = np.asarray([s[2][index] for s in traces])
        sustained = (bits[1:]==3)&np.asarray([s[0] for s in traces[1:]],dtype=bool)
        sustained_start = first(np.lib.stride_tricks.sliding_window_view(sustained,3).all(axis=1))
        output[body['subjects'][index]] = dict(first_contact=first(bits!=0),first_bilateral=first(bits==3),
            sustained_closed_bilateral=sustained_start+1 if sustained_start is not None else None,
            first_move_2cm=first(np.linalg.norm(pos-pos[0],axis=1)>.02),max_rise_metres=float(pos[:,2].max()-pos[0,2]))
    goals = np.asarray([s[-1] for s in body['samples']],dtype=bool)
    predicates = [dict(predicate=goal,first_true=first(goals[:,i]),final=bool(goals[-1,i])) for i,goal in enumerate(body['goals'])]
    return dict(pots=output,goal_predicates=predicates)


def run(index):
    from simulator_logging import prepare_simulator_logging
    from v291_refresh_failure_physics.replay import artifact, simulate

    plan = checked()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and index in (7,8)
    job = os.environ['SLURM_JOB_ID']
    output = BASE/f'CPU_{job}_i{index:02}'
    output.mkdir()
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(VENDOR))
    prepare_simulator_logging(output)
    rows = {}
    for cid,entry in plan['rows'].items():
        if entry['case']['spec']['init_state_id']!=index:
            continue
        data = {}
        for name,record in entry['physical_records'].items():
            folder = Path(record['path'])
            proven = artifact(folder,record['success'],record['steps'],record['action_sha256'],entry['case'])
            reused = cid in plan['saved_clean']
            if reused:
                assert name=='native' and entry['case']['suite']=='clean'
                trace = Path(plan['saved_clean'][cid])
                delta = None
            else:
                trace = output/f'{cid}_{name}.json'
                delta = simulate(entry,proven,trace)['initial_sim_max_delta']
            body = read(trace)
            assert len(body['samples'])==record['steps']+1 and bool(all(body['samples'][-1][-1])) is record['success']
            data[name] = dict(**stages(body),steps=record['steps'],success=record['success'],reused_saved_physics=reused,
                              initial_sim_max_delta=delta,trace=str(trace),trace_sha256=sha(trace),
                              action_sha256=record['action_sha256'])
        rows[cid] = dict(controls=data,reused_exact_actions=entry['identical_commands'])
        print('TWO_POT_REPLAYED',cid,list(data),flush=True)
    assert len(rows)==3
    write(output/'completed.json',dict(job=job,init=index,plan=plan['identity_sha256'],rows=rows))


def audit(jobs):
    plan = checked()
    rows = {}
    for index,job in zip((7,8),jobs,strict=True):
        status = subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True)
        assert f'{job}|COMPLETED|0:0' in status.splitlines()
        result = read(BASE/f'CPU_{job}_i{index:02}/completed.json')
        assert (result['job'],result['init'],result['plan'])==(job,index,plan['identity_sha256'])
        assert len(result['rows'])==3 and not rows.keys()&result['rows'].keys()
        rows.update(result['rows'])
    assert rows.keys()==plan['rows'].keys()
    for cid,group in rows.items():
        entry = plan['rows'][cid]
        assert group['reused_exact_actions']==entry['identical_commands'] and group['controls'].keys()==entry['physical_records'].keys()
        for arm,result in group['controls'].items():
            receipt = entry['physical_records'][arm]
            assert result['action_sha256']==receipt['action_sha256'] and result['steps']==receipt['steps']
            assert result['success'] is receipt['success'] and sha(result['trace'])==result['trace_sha256']
            assert (all(g['final'] for g in result['goal_predicates'])) is result['success']
    output = BASE/'verified.json'
    assert not output.exists()
    write(output,dict(utc=now(),plan=plan['identity_sha256'],jobs=jobs,rows=rows,new_policy_scores=0,optimizer_updates=0))
    print('TWO_POT_STAGES_VERIFIED',len(rows),sum(len(r['controls']) for r in rows.values()),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='mode',required=True)
    freeze_args = command.add_parser('freeze')
    freeze_args.add_argument('stall')
    freeze_args.add_argument('early')
    freeze_args.add_argument('--reuse-clean',nargs=2,required=True)
    command.add_parser('run').add_argument('index',type=int)
    command.add_parser('audit').add_argument('jobs',nargs=2)
    args = vars(parser.parse_args())
    {'freeze':freeze,'run':run,'audit':audit}[args.pop('mode')](**args)
