"""Localize the failure in the first active future-noise Plus trial."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
EVIDENCE = BASE.parent/'v499_authorized_ice_evaluation/first_active_plus_7254922.json'
MECHANICS = BASE.parent/'v208_query_free_background_mechanics/verified_mechanics.json'
PROTOCOL = BASE.parent/'v110_key_selected_evaluation/evaluation_protocol.json'
NATIVE = BASE.parent/'v184_query_free_wrist_policy/development/summary.json'
VENDOR = ROOT/'phase1/vendor/LIBERO'


def read(path):
    return json.loads(Path(path).read_text())


def freeze():
    evidence = read(EVIDENCE)
    cid = evidence['case_id']
    case, = (row for row in read(PROTOCOL)['cases'] if row['case_id']==cid)
    assert case['suite']=='plus' and case['category']=='Background Textures' and evidence['scoped_partial_case']
    old, = (r for r in read(NATIVE)['rows'] if r['arm']=='query_free_wrist_alignment' and r['case_id']==cid)
    archived, = (r for r in read(MECHANICS)['rows'] if r['case']==cid)
    current = read(evidence['metadata'])
    pair = dict(native=(old['metadata'],evidence['native_actions_sha256'],old['steps'],bool(old['success'])),
                future_resample=(evidence['metadata'],evidence['candidate_actions_sha256'],current['steps'],current['success']))
    vendor = VENDOR/'libero/libero'
    bddl = vendor/'bddl_files/libero_10'/f"{case['spec']['base_task_name']}.bddl"
    initial = vendor/'init_files/libero_10'/f"{case['spec']['base_task_name']}.pruned_init"
    sources = {Path(__file__), BASE/'REPLAY.sbatch', EVIDENCE, MECHANICS, PROTOCOL, NATIVE, bddl, initial,
               Path(case['canonical_start_reference']), BASE.parent/'v291_refresh_failure_physics/replay.py',
               BASE.parent/'v149_background_contact_replay/replay.py'}
    for metadata, commands, _, _ in pair.values():
        folder = Path(metadata).parent
        assert sha(folder/'actions.npy')==commands
        sources.update(folder/x for x in ('metadata.json','raw_initial_state_guard.json','canonical_start_guard.json',
                                           'actions.npy','initial_sim_state.npy'))
    plan = dict(case=case,target=archived['first_moved_object_in_clean_reference'], bddl=str(bddl), initial=str(initial),
                selection='First independently checked active future resample, selected by execution order before mechanics readback.',
                intervention_step=evidence['first_actual_changed_step'], pair=pair, existing_stage=archived['query_free']['background'],
                sources={str(f):sha(f) for f in sorted(sources)},new_policy_scores=0,optimizer_updates=0)
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN,plan)
    print('STALL_MECHANICS_LOCKED',cid,plan['identity_sha256'],flush=True)


def run():
    from simulator_logging import prepare_simulator_logging
    from v291_refresh_failure_physics.replay import artifact, simulate

    plan = read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in plan['sources'].items()) and os.environ['CUDA_VISIBLE_DEVICES']==''
    job = os.environ['SLURM_JOB_ID']
    output = BASE/f'CPU_{job}'
    output.mkdir()
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(VENDOR))
    prepare_simulator_logging(output)
    result = {}
    for name,(metadata,commands,steps,success) in plan['pair'].items():
        trace = output/f'{name}.json'
        verified = artifact(Path(metadata).parent,success,steps,commands,plan['case'])
        metrics = simulate(plan,verified,trace)
        body = read(trace)
        index = body['subjects'].index(plan['target'])
        samples = body['samples']
        instant = plan['intervention_step']
        metrics.update(first_bilateral_contact=next((i for i,s in enumerate(samples) if s[1][index]==3),None),
                       target_max_rise_metres=max(s[2][index][2] for s in samples)-samples[0][2][index][2],
                       post_intervention_closed_bilateral_steps=sum(bool(s[0]) and s[1][index]==3 for s in samples[instant+1:]),
                       final_goals=[dict(predicate=g,fulfilled=f) for g,f in zip(body['goals'],samples[-1][-1],strict=True)],
                       trace=str(trace),trace_sha256=sha(trace),action_sha256=commands)
        result[name] = metrics
    left,right = (read(result[key]['trace']) for key in ('native','future_resample'))
    assert left['samples'][:plan['intervention_step']+1]==right['samples'][:plan['intervention_step']+1]
    old = plan['existing_stage']
    baseline = result['native']
    assert baseline['first_contact']==old['first_contact'] and baseline['first_bilateral_contact']==old['first_bilateral']
    assert baseline['first_move_2cm']==old['first_move_2cm'] and abs(baseline['target_max_rise_metres']-old['max_rise_m'])<1e-8
    out = BASE/'verified.json'
    assert not out.exists()
    write(out,dict(utc=now(),job=job,case=plan['case']['case_id'],target=plan['target'],plan=plan['identity_sha256'],
                   rows=result,new_policy_scores=0,optimizer_updates=0))
    print('STALL_MECHANICS_VERIFIED',result,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[parser.parse_args().mode]()
