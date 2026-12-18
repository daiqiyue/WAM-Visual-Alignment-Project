"""Compare the first rescued rollout with its two frozen endpoint policies."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
ALIGN = BASE.parent
CID = 'plus_t05_c2_v1_i08'
PREFIX = ALIGN/'v499_authorized_ice_evaluation/early_switch_progress_20261123T184334Z.json'
CONTROL = ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json'
LOCK = ALIGN/'v497_early_envelope_policy_switch/development/early_envelope_policy_switch/plan.json'
ANCHOR = ALIGN/'v184_query_free_wrist_policy/development/summary.json'
DONOR = ALIGN/'v119_wrist_change/paired_eval/20000/summary.json'
VENDOR = ROOT/'phase1/vendor/LIBERO'


def read(path):
    return json.loads(Path(path).read_text())


def freeze():
    assert not PLAN.exists()
    snapshot, original = read(PREFIX), read(LOCK)
    assert snapshot['plan']==original['identity_sha256']
    gain, = (x for x in snapshot['rows'] if x['success'] and not x['native_success'])
    assert gain['case']==CID and gain['switch_step']==gain['first_actual_change']==24
    case, = (x for x in read(CONTROL)['cases'] if x['case_id']==CID)
    paths = {Path(__file__), BASE/'REPLAY.sbatch', PREFIX, CONTROL, LOCK, ANCHOR, DONOR,
             ALIGN/'v291_refresh_failure_physics/replay.py', ALIGN/'v149_background_contact_replay/replay.py'}
    specs = {'anchor':(ANCHOR,'query_free_wrist_alignment'), 'donor':(DONOR,'change_weighted_wrist'),
             'matched_native':(ANCHOR,'matched_native'), 'uniform_wrist':(DONOR,'uniform_wrist')}
    records = {}
    for name,(source,arm) in specs.items():
        row, = (x for x in read(source)['rows'] if x['case_id']==CID and x['arm']==arm)
        if name in original['recipe']:
            assert row['checkpoint_sha256']==original['recipe'][name]
        records[name] = dict(path=str(Path(row['metadata']).parent),steps=row['steps'],success=bool(row['success']),
                             action_sha256=row['executed_action_array_sha256'],model=row['checkpoint_sha256'])
    records['mid_rollout_switch'] = dict(path=str(Path(gain['video']).parent),steps=gain['steps'],success=True,
                                        action_sha256=gain['actual_action_sha256'],model='v184 then v119 at step 24')
    assert not records['anchor']['success'] and not records['donor']['success']
    for row in records.values():
        folder = Path(row['path'])
        meta = read(folder/'metadata.json')
        assert meta['status']=='completed' and meta['case_id']==CID and not meta['exceptions']
        assert meta['success'] is row['success'] and sha(folder/'actions.npy')==row['action_sha256']
        paths.update(folder/x for x in ('actions.npy','metadata.json','initial_sim_state.npy','canonical_start_guard.json',
                                        'raw_initial_state_guard.json'))
    vendor = VENDOR/'libero/libero'
    task = case['spec']['base_task_name']
    bddl = vendor/'bddl_files/libero_10'/f'{task}.bddl'
    initial = vendor/'init_files/libero_10'/f'{task}.pruned_init'
    paths.update((bddl,initial,Path(case['canonical_start_reference'])))
    plan = dict(case=case,bddl=str(bddl),initial=str(initial),target='black_book_1',records=records,switch_step=24,
                selection='First independently audited outcome gain of the early switch in fixed direct Plus.',
                validation='Compare native anchor, donor from reset, two archived successful models, and actual switch.',
                sources={str(p):sha(p) for p in sorted(paths)},new_policy_scores=0,optimizer_updates=0)
    plan['identity_sha256'] = digest(plan)
    write(PLAN,plan)
    print('EARLY_SWITCH_GAIN_LOCKED',plan['identity_sha256'],flush=True)


def run():
    from simulator_logging import prepare_simulator_logging
    from v291_refresh_failure_physics.replay import artifact, simulate

    plan = read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in plan['sources'].items()) and os.environ['CUDA_VISIBLE_DEVICES']==''
    job = os.environ['SLURM_JOB_ID']
    out = BASE/f'CPU_{job}'
    out.mkdir()
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(VENDOR))
    prepare_simulator_logging(out)
    result = {}
    for arm,record in plan['records'].items():
        folder = Path(record['path'])
        source = artifact(folder,record['success'],record['steps'],record['action_sha256'],plan['case'])
        trace = out/f'{arm}.json'
        observed = simulate(plan,source,trace)
        result[arm] = dict(**observed,success=record['success'],trace=str(trace),sha256=sha(trace),
                           model=record['model'],action_sha256=record['action_sha256'])
        print('SWITCH_GAIN_REPLAY',arm,observed['first_contact'],observed['sustained_bilateral'],observed['goal_steps'],flush=True)
    pair = [read(result[arm]['trace'])['samples'] for arm in ('anchor','mid_rollout_switch')]
    limit = plan['switch_step']+1
    assert pair[0][:limit]==pair[1][:limit]
    output = BASE/'verified.json'
    assert not output.exists()
    write(output,dict(utc=now(),job=job,plan=plan['identity_sha256'],case=CID,rows=result,new_policy_scores=0,optimizer_updates=0))
    print('SWITCH_GAIN_PHASES_VERIFIED',len(result),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[cli.parse_args().stage]()
