"""Locate all real future-slot interventions relative to grasp and task progress."""

from argparse import ArgumentParser
from itertools import takewhile
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
NATIVE = BASE.parent/'v184_query_free_wrist_policy/development/summary.json'
PROTOCOL = BASE.parent/'v110_key_selected_evaluation/evaluation_protocol.json'
REFERENCE = BASE.parent/'v208_query_free_background_mechanics/verified_mechanics.json'
BLACK_BOWL = BASE.parent/'v503_future_stall_mechanics/verified.json'
TWO_POT = BASE.parent/'v504_two_pot_stages/verified.json'
VENDOR = ROOT/'phase1/vendor/LIBERO'


def read(path):
    return json.loads(Path(path).read_text())


def freeze(paired):
    assert not PLAN.exists()
    summary, protocol = read(paired), read(PROTOCOL)
    assert summary['directly_checked']==summary['full_development_count']==120
    active = [r for r in summary['rows'] if r['active_steps']]
    assert len(active)==summary['paired_counts']['triggered']['n']==7
    native = {r['case_id']:r for r in read(NATIVE)['rows'] if r['arm']=='query_free_wrist_alignment'}
    cases = {r['case_id']:r for r in protocol['cases']}
    targets = {r['clean']:r['first_moved_object_in_clean_reference'] for r in read(REFERENCE)['rows']}
    bowl, pots = read(BLACK_BOWL), read(TWO_POT)
    saved = {bowl['case']:{'native':bowl['rows']['native'],'intervention':bowl['rows']['future_resample']}}
    for cid,row in pots['rows'].items():
        if 'future_stall' in row['controls']:
            saved[cid] = {'native':row['controls']['native'],'intervention':row['controls']['future_stall']}
    assert set(saved)<= {item['case_id'] for item in active}
    sources = {Path(__file__),BASE/'REPLAY.sbatch',BASE/'AUDIT.sbatch',Path(paired),NATIVE,PROTOCOL,REFERENCE,BLACK_BOWL,TWO_POT,
               BASE.parent/'v291_refresh_failure_physics/replay.py',BASE.parent/'v149_background_contact_replay/replay.py'}
    rows = {}
    for observed in active:
        cid = observed['case_id']
        case, origin = cases[cid], native[cid]
        assert observed['category']==case['category'] and case['suite']=='plus'
        records = {}
        for name, metadata, action in (('native',origin['metadata'],observed['baseline_action_sha256']),
                                       ('intervention',observed['metadata'],observed['action_sha256'])):
            folder = Path(metadata).parent
            packet = read(metadata)
            assert packet['status']=='completed' and packet['case_id']==cid and not packet['exceptions']
            assert sha(folder/'actions.npy')==action
            record = dict(path=str(folder),steps=packet['steps'],success=packet['success'],action_sha256=action)
            if cid in saved:
                previous = saved[cid][name]
                assert previous.get('action_sha256',previous.get('actions_sha256'))==action
                assert sha(previous['trace'])==previous['trace_sha256']
                record['saved_trace'] = previous['trace']
                sources.add(Path(previous['trace']))
            records[name] = record
            sources.update(folder/x for x in ('metadata.json','actions.npy','initial_sim_state.npy','canonical_start_guard.json',
                                              'raw_initial_state_guard.json'))
        vendor = VENDOR/'libero/libero'
        task = case['spec']['base_task_name']
        bddl = vendor/'bddl_files/libero_10'/f'{task}.bddl'
        initializer = vendor/'init_files/libero_10'/f'{task}.pruned_init'
        sources.update((bddl,initializer,Path(case['canonical_start_reference'])))
        clean = f"clean_t{case['task_index']:02}_i{case['spec']['init_state_id']:02}"
        rows[cid] = dict(case=case,bddl=str(bddl),initial=str(initializer),target=targets[clean],records=records,
                         intervention_steps=observed['active_steps'],first_actual_change=observed['first_changed_step'])
    plan = dict(rows=rows,optimizer_updates=0,new_policy_scores=0,original_plus_cases=120,
                selection='All naturally triggered cases in the complete independent Plus readback. Outcomes do not enter selection.',
                sources={str(f):sha(f) for f in sorted(sources)})
    plan['identity_sha256'] = digest(plan)
    write(PLAN,plan)
    print('STALL_PHASE_LOCKED',plan['identity_sha256'],len(rows),flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    return p


def motion_phase(body, instant):
    prefix = body['samples'][:instant+1]
    assert len(prefix)==instant+1
    indices = [i for i,flag in enumerate(body['movable']) if flag]
    grasps, objects = [], {}
    for i in indices:
        positions = np.asarray([s[2][i] for s in prefix])
        sustained = [bool(s[0]) and s[1][i]==3 for s in prefix[1:]]
        engaged = [k+1 for k in range(len(sustained)-2) if all(sustained[k:k+3])]
        if engaged:
            grasps.append(body['subjects'][i])
        objects[body['subjects'][i]] = dict(stable_grasp=engaged[0] if engaged else None,
             current_contact_bits=prefix[-1][1][i],current_run_closed_bilateral=sum(1 for _ in takewhile(bool,reversed(sustained))),
             max_displacement=float(np.linalg.norm(positions-positions[0],axis=1).max()),
             max_rise=float(positions[:,2].max()-positions[0,2]))
    goals = [dict(name=g,already_done=bool(prefix[-1][-1][i]),initially_done=bool(prefix[0][-1][i]))
             for i,g in enumerate(body['goals'])]
    movable_goals = sum(g['already_done'] and not g['initially_done'] and g['name'][1] in objects for g in goals)
    return dict(step=instant,previous_stable_grasps=grasps,completed_new_movable_goals=movable_goals,objects=objects,goals=goals)


def run(part):
    from simulator_logging import prepare_simulator_logging
    from v291_refresh_failure_physics.replay import artifact, simulate

    plan = checked()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and part in (0,1,2)
    job = os.environ['SLURM_JOB_ID']
    out = BASE/f'CPU_{job}'
    out.mkdir()
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(VENDOR))
    prepare_simulator_logging(out)
    rows = {}
    for cid in sorted(plan['rows'])[part::3]:
        entry = plan['rows'][cid]
        stage, body = {}, {}
        instant = entry['intervention_steps'][0]
        for arm,record in entry['records'].items():
            proven = artifact(Path(record['path']),record['success'],record['steps'],record['action_sha256'],entry['case'])
            if 'saved_trace' in record:
                trace = Path(record['saved_trace'])
            else:
                trace = out/f'{cid}_{arm}.json'
                simulate(entry,proven,trace)
            body[arm] = read(trace)
            assert len(body[arm]['samples'])==record['steps']+1
            assert bool(all(body[arm]['samples'][-1][-1])) is record['success']
            stage[arm] = dict(success=record['success'],steps=record['steps'],trace=str(trace),sha256=sha(trace),
                              trigger_state=motion_phase(body[arm],instant),terminal=motion_phase(body[arm],record['steps']))
        assert body['native']['samples'][:instant+1]==body['intervention']['samples'][:instant+1]
        rows[cid] = dict(category=entry['case']['category'],trigger=instant,actual_changed=entry['first_actual_change'],arms=stage)
        print('STALL_PHASE_CASE',cid,instant,stage['native']['trigger_state']['previous_stable_grasps'],flush=True)
    write(out/'completed.json',dict(part=part,job=job,plan=plan['identity_sha256'],rows=rows))


def audit(jobs):
    plan = checked()
    rows = {}
    for part,job in enumerate(jobs):
        status = subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True)
        assert f'{job}|COMPLETED|0:0' in status.splitlines()
        packet = read(BASE/f'CPU_{job}/completed.json')
        assert (packet['part'],packet['job'],packet['plan'])==(part,job,plan['identity_sha256'])
        assert set(packet['rows'])==set(sorted(plan['rows'])[part::3])
        rows.update(packet['rows'])
    assert len(rows)==7
    assert all(sha(r['trace'])==r['sha256'] for row in rows.values() for r in row['arms'].values())
    output = BASE/'verified.json'
    assert not output.exists()
    write(output,dict(utc=now(),plan=plan['identity_sha256'],jobs=jobs,rows=rows,optimizer_updates=0,new_policy_scores=0))
    print('STALL_PHASE_VERIFIED',len(rows),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage',required=True)
    sub.add_parser('freeze').add_argument('paired')
    sub.add_parser('run').add_argument('part',type=int)
    sub.add_parser('audit').add_argument('jobs',nargs=3)
    args = vars(parser.parse_args())
    {'freeze':freeze,'run':run,'audit':audit}[args.pop('stage')](**args)
