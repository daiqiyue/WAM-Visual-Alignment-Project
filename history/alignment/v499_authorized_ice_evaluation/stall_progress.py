"""Independently read valid pairs from the completed prefix of each active shard."""

from collections import Counter
from hashlib import sha256
import json
from math import ulp
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v490_closed_stall_noise.calibration import Detector, dataset
from v499_authorized_ice_evaluation.recover import identity, PROTOCOL, read


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'v490_closed_stall_noise'
NATIVE = HERE.parent / 'v184_query_free_wrist_policy/development/summary.json'


def check(case, row, state, lock, native):
    cid = case['case_id']
    assert cid == row['case_id'] and case['suite'] == 'plus' and type(row['success']) is bool
    folder = ROOT / 'rollout_storage/rollouts/plus' / cid
    metadata_path = folder / 'metadata.json'
    info = read(metadata_path)
    assert row == {key: info[key] for key in ('case_id','steps','success')}
    assert info['status'] == 'completed' and not info['exceptions'] and info['GPU_job'] == state['job']
    assert info['eval_plan_sha256'] == lock['identity_sha256'] and info['protocol_sha256'] == lock['protocol']
    assert info['checkpoint_sha256'] == lock['checkpoint']['receipt']['sha256']
    assert info['reset_and_all_chunk_seeds_verified'] and info['replan_steps'] == lock['stride'] == 8
    reset = read(folder/'reset.json')
    assert reset['counter'] == reset['action_chunk_index'] == reset['reference_cache_entries_after'] == 0
    assert reset['RNG_seed'] == case['spec']['policy_seed']
    canonical = read(case['canonical_start_reference'])
    guard = read(folder/'canonical_start_guard.json')
    assert guard['passed'] and guard['actual'] == canonical and read(folder/'raw_initial_state_guard.json')['passed']
    assert sha(case['canonical_start_reference']) == case['canonical_reference_sha256']
    action_file = folder/'actions.npy'
    native_file = Path(native['metadata']).with_name('actions.npy')
    actual, reference, planned = [np.load(f,allow_pickle=False) for f in (action_file,native_file,folder/'planned.npy')]
    assert sha(native_file) == native['executed_action_array_sha256'] and actual.shape == (row['steps'],7)
    assert np.isfinite(actual).all() and np.isfinite(planned).all()
    trace_path = folder/'closed_stall_trace.jsonl'
    notes = [json.loads(line) for line in trace_path.read_text().splitlines()]
    trace = [json.loads(line) for line in (folder/'action_trace.jsonl').read_text().splitlines()]
    assert len(notes)==len(trace)==(row['steps']+7)//8 and planned.shape==(len(notes),8,7)
    predicted = planned.reshape(-1,7)[:row['steps']].copy()
    predicted[:,6] = np.where(predicted[:,6] < .5,1.,-1.)
    np.testing.assert_array_equal(actual,predicted)
    detector = Detector(lock['thresholds'][dataset.label(canonical['instruction'])])
    previous_closed, active = False, []
    max_displacement_delta, rounded_displacements = 0., 0
    for i,(note,action_record,block) in enumerate(zip(notes,trace,planned,strict=True)):
        event = detector.observe(note['xyz'],previous_closed)
        previous_closed = bool((block[:,6] < .5).all())
        seed = reset['RNG_seed']+i
        assert action_record == dict(replan=i,step=8*i,video_seed=seed,action_seed=seed+1,action_sha256=sha256(block.tobytes()).hexdigest())
        expected = dict(**event,step=8*i,native_video_seed=seed,action_seed=seed+1,
                        future_draw_seed=seed+lock['future_offset'] if event['active'] else None,
                        local_generator_only=True,observed_latent_verified=event['active'])
        recorded_distance, expected_distance = note['displacement'], expected['displacement']
        if recorded_distance != expected_distance:
            assert recorded_distance is not None and expected_distance is not None
            delta = abs(recorded_distance-expected_distance)
            assert delta <= 4*ulp(max(abs(recorded_distance),abs(expected_distance))), (cid,i,recorded_distance,expected_distance)
            max_displacement_delta = max(max_displacement_delta,delta)
            rounded_displacements += 1
            expected['displacement'] = recorded_distance
        assert note == expected, (cid,i,note,expected)
        if event['active']:
            active.append(i*8)
    comparable = min(len(actual),len(reference))
    changed = np.flatnonzero((actual[:comparable]!=reference[:comparable]).any(axis=1))
    if active:
        assert not (changed < active[0]).any()
    else:
        assert not len(changed) and len(actual)==len(reference) and row['success']==bool(native['success'])
    steps_outside_overlap = abs(len(actual)-len(reference))
    return dict(case_id=cid,shard=state['shard'],category=case['category'],job=state['job'],success=row['success'],
                native_success=bool(native['success']),steps=len(actual),native_steps=len(reference),active_steps=active,
                first_changed_step=int(changed[0]) if len(changed) else None,changed_paired_steps=len(changed),
                steps_outside_overlap=steps_outside_overlap,metadata=str(metadata_path),action_sha256=sha(action_file),
                rounded_displacements=rounded_displacements,max_displacement_readback_delta=max_displacement_delta,
                baseline_action_sha256=native['executed_action_array_sha256'],intervention_trace_sha256=sha(trace_path))


def main():
    plan = read(ROOT/'plan.json')
    protocol = read(PROTOCOL)
    assert plan['identity_sha256'] == identity(plan) and plan['protocol'] == protocol['identity_sha256'] == identity(protocol)
    cases = protocol['cases']
    assert len(cases)==140 and plan['cases']==[r['case_id'] for r in cases]
    native = {r['case_id']:r for r in read(NATIVE)['rows'] if r['arm']=='query_free_wrist_alignment'}
    assert set(native)==set(plan['cases'])
    replacements = {int(shard):job for name,shard,_,job in (line.split() for line in (HERE/'replacement_jobs.tsv').read_text().splitlines())
                    if name=='stall' and shard.isdecimal()}
    assert set(replacements)==set(range(1,7))
    states, rows = {}, []
    for shard,job in sorted(replacements.items()):
        path = ROOT/f'GPU_{job}/status.json'
        if not path.is_file():
            continue
        snapshot = path.read_bytes()
        state = json.loads(snapshot)
        assert state['eval_plan_sha256']==plan['identity_sha256'] and (state['job'],state['shard'])==(job,shard)
        selected = cases[20*shard:20*(shard+1)]
        observed = state['results']
        assert 0<=len(observed)<=20 and (state['status']!='completed' or len(observed)==20)
        states[job] = dict(shard=shard,state=state['status'],observed=len(observed),sha256=sha256(snapshot).hexdigest())
        for row, case in zip(observed, selected[:len(observed)], strict=True):
            rows.append(check(case,row,state,plan,native[case['case_id']]))
    assert len({row['case_id'] for row in rows})==len(rows)
    counts = {}
    for name in ('all','Light Conditions','Background Textures','Sensor Noise','triggered'):
        values = [r for r in rows if name=='all' or name==r['category'] or name=='triggered' and r['active_steps']]
        count = Counter(n=len(values),success=sum(r['success'] for r in values),native=sum(r['native_success'] for r in values),
                        triggered=sum(bool(r['active_steps']) for r in values),
                        gains=sum(r['success'] and not r['native_success'] for r in values),
                        losses=sum(r['native_success'] and not r['success'] for r in values))
        counts[name] = dict(count)
    utc = now()
    stem = utc[:19].replace('-','').replace(':','')+'Z'
    output = HERE/f'stall_progress_{stem}.json'
    assert not output.exists()
    write(output,dict(utc=utc,plan=plan['identity_sha256'],native_source_sha256=sha(NATIVE),states=states,rows=rows,
                      paired_counts=counts,directly_checked=len(rows),full_development_count=120,
                      official_audit_required=True))
    print(output, counts, flush=True)


if __name__=='__main__':
    main()
