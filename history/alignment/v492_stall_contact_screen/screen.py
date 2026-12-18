"""Check if the archived grasp-state readout protects held objects during stalls."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from v33.common import sha, write
from v217_visual_proprio_reliability import contact_replan
from v425_clean_trajectory_switch import gate as archive
from v490_closed_stall_noise import calibration
from v490_closed_stall_noise import evaluate as stall


ROOT = Path(__file__).resolve().parent
READOUT = (ROOT.parent / 'v217_visual_proprio_reliability/contact_observability/replan_readback.json')
TRANSFER = READOUT.parent / 'background_transfer'
SOURCE = archive.HERE / 'verified_140.json'
OLD_OPPORTUNITIES = calibration.ROOT / 'archived_opportunity.json'


def main():
    plan, protocol = stall.checked()
    fitted = stall.read(READOUT)
    assert fitted['original_clean_only'] and fitted['coverage_step'] == calibration.STRIDE
    assert fitted['policy_updates'] == fitted['new_rollouts'] == 0
    model = fitted['fit_results']['replan_history']
    threshold = model['fixed_decision_threshold']
    assert threshold == .5
    center, scale, beta = (np.asarray(model[name]) for name in ('center','scale','coefficient'))
    old = stall.read(OLD_OPPORTUNITIES)
    roster = {row['case']: row for row in old['rows']}
    references = {case['case_id']: case for case in protocol['cases']}
    native = stall.prior.raw_roster()
    pairs = stall.read(SOURCE)
    assert sha(SOURCE) == old['source'] and len(pairs['rows']) == old['stats']['Clean']['n'] + old['stats']['Plus']['n'] == 140
    inputs = {str(p): sha(p) for p in (Path(__file__), READOUT, SOURCE, OLD_OPPORTUNITIES, stall.PLAN, Path(contact_replan.__file__))}
    physical = {}
    for path in sorted(TRANSFER.glob('CPU_*/completed.json')):
        inputs[str(path)] = sha(path)
        for case in stall.read(path)['cases']:
            if case['arm'] != 'query_free' or not (case['replay_eligible'] and case['archived_terminal_match']):
                continue
            assert case['case'] not in physical
            physical[case['case']] = {row['frame']: row for row in case['rows']}
    assert len(physical) == 40
    rows = {}
    for member in pairs['rows']:
        cid = member['case']
        reference = references[cid]
        raw = native[cid]
        old_row = roster[cid]
        source = Path(member['metadata']).with_name('trajectory_route.jsonl')
        assert sha(source) == member['trace_sha256']
        inputs[str(source)] = member['trace_sha256']
        notes = [json.loads(line) for line in source.read_text().splitlines()]
        prefix = member['switch_step']
        states = np.asarray([note['proprio'] for note in notes if prefix is None or note['step'] <= prefix], dtype=np.float64)
        assert states.shape == (old_row['observed_native_replans'], 8)
        commands_path = Path(raw['metadata']).with_name('actions.npy')
        assert sha(commands_path) == raw['executed_action_array_sha256']
        inputs[str(commands_path)] = raw['executed_action_array_sha256']
        commands = np.load(commands_path, allow_pickle=False)
        instruction = stall.read(reference['canonical_start_reference'])['instruction']
        decision = calibration.Detector(plan['thresholds'][archive.label(instruction)])
        options = []
        for index, state in enumerate(states):
            step = index * calibration.STRIDE
            closed = step > 0 and bool((commands[step-8:step, 6] > 0).all())
            stall_event = decision.observe(state[:3], closed)
            if stall_event['closed_stall_blocks'] < decision.threshold:
                continue
            assert index >= 3 and closed
            opens = np.flatnonzero(commands[:step, 6] < 0)
            distance_since_open = step - 1 - int(opens[-1]) if len(opens) else step
            assert distance_since_open >= 24
            features = contact_replan.replan_features({0: states[index-2], 8: states[index-1], 16:state}, 16, distance_since_open)
            probability = float(expit(((np.asarray(features)-center)/scale) @ beta + model['bias']))
            measured = physical.get(cid, {}).get(step)
            if measured is not None:
                assert abs(probability-measured['score']) <= 1e-4
            options.append(dict(step=step, score_held=probability, low_held=probability < threshold,
                                archived_physical_held=None if measured is None else measured['held']))
        assert (options[0]['step'] if options else None) == old_row['earliest_trigger']
        rows[cid] = dict(category=reference['category'], native_success=bool(raw['success']), truncated_at=prefix,
                          options=options, low_held_options=[item['step'] for item in options if item['low_held']])
    report = {}
    for category in ('Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'Plus'):
        selected = [row for row in rows.values() if category == row['category'] or category == 'Plus' and row['category'] != 'Clean']
        unguarded = [row for row in selected if row['options']]
        low_held = [row for row in selected if row['low_held_options']]
        summary = lambda cases: dict(cases=len(cases), native_success=sum(row['native_success'] for row in cases))
        report[category] = dict(total=len(selected), unguarded=summary(unguarded), low_held=summary(low_held),
                                right_censored=sum(row['truncated_at'] is not None for row in selected))
    output = ROOT/'verified.json'
    assert not output.exists()
    write(output, dict(inputs=inputs, report=report, rows=rows, fixed_held_threshold=threshold,
                       no_model_fit=True, no_policy_updates=True, no_new_scored_rollouts=True))
    print('CLOSED_STALL_CONTACT_SCREEN', report, flush=True)


if __name__ == '__main__':
    main()
