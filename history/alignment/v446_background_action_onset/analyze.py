"""Measure how long a background-induced action correction stays valid."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
PLAN = ROOT / 'plan.json'
INVENTORY = BASE / 'v184_query_free_wrist_policy/development/summary.json'
TIME = BASE / 'v325_temporal_background_causality/plan.json'
ACTIONS = BASE / 'v251_pregrasp_action_causality/GPU_7222482/completed.json'
COVERAGE = BASE / 'v445_archived_policy_coverage/completed.json'
STAGES = ('start', 'lead32', 'lead16')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, result):
    with path.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


def metrics(clean, plus, clean_closed, plus_closed):
    assert clean.shape == plus.shape == (8, 7) and np.isfinite(clean).all() and np.isfinite(plus).all()
    xyz = clean[:4, :3] - plus[:4, :3]
    return dict(xyz_rms=float(np.sqrt(np.mean(xyz**2))),
                rotation_rms=float(np.sqrt(np.mean((clean[:4, 3:6] - plus[:4, 3:6])**2))),
                xyz_clean_minus_plus=xyz.mean(axis=0).tolist(),
                early_gripper_commands=int((plus_closed & ~clean_closed).sum()),
                missed_gripper_commands=int((~plus_closed & clean_closed).sum()))


def carry(source, clean, plus):
    offset = np.asarray(source['xyz_clean_minus_plus'])
    instantaneous = (clean[:4, :3] - plus[:4, :3]).mean(axis=0)
    candidate = plus[:4, :3] + offset
    error = clean[:4, :3] - candidate
    denom = float(np.linalg.norm(offset) * np.linalg.norm(instantaneous))
    return dict(error=float(np.sqrt(np.mean(error**2))),
                clipped_error=float(np.sqrt(np.mean((clean[:4, :3] - candidate.clip(-1, 1))**2))),
                cosine=float(np.dot(offset, instantaneous) / denom) if denom > 1e-12 else None)


def freeze():
    t, c = read(TIME), read(COVERAGE)
    assert len(t['pairs']) == 40 and set(t['leads']) == {16, 32}
    assert len(c['synopsis']['Background Textures']['failed_all']) == 23
    fixture = np.zeros((8, 7))
    truth = fixture.copy()
    truth[:, :3] = 0.2
    closure = np.zeros(8, dtype=bool)
    source = metrics(truth, fixture, closure, closure)
    assert abs(source['xyz_rms'] - .2) < 1e-12
    assert carry(source, truth, fixture)['error'] < 1e-12
    assert abs(carry(source, -truth, fixture)['error'] - .4) < 1e-12
    write(PLAN, dict(sources={str(p): sha(p) for p in (Path(__file__), INVENTORY, TIME, ACTIONS, COVERAGE)},
        stages=STAGES, cases=t['pairs'], fixed_failure_cohort=c['synopsis']['Background Textures']['failed_all'],
        exact_physics='At start compare archive guard state, proprio, instruction and seeds. For later states reuse v251 paired proposals on fixed states from clean trajectory.',
        action_contract='Compare the first four translation and rotation commands, eight gripper commands. Executed gripper close is +1 at reset; pregrasp policy output 0 is closed.',
        phase_transfer='Add earlier mean four-step XYZ discrepancy to each later proposed command. Clip to unit actuator range for sensitivity; no fitting.',
        limitation='Across stage measurements have different observations, state and noise seeds. The two later states are archived clean trajectories. Not a diagnosis of per-step failed rollout dynamics.',
        no_training=True, no_new_rollouts=True, formal_holdout_accessed=False))


def first_plan(record):
    folder = Path(record['metadata']).parent
    guard = folder / 'canonical_start_guard.json'
    path = folder / 'actions.npy'
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == record['executed_action_array_sha256']
    recorded = np.load(BytesIO(raw), allow_pickle=False)
    sample = recorded[:8].astype(np.float64)
    assert len(sample) == 8 and np.isin(sample[:, 6], (-1, 1)).all()
    stamp = read(guard)
    assert stamp['passed']
    return sample, stamp['actual'], {str(path): record['executed_action_array_sha256'], str(guard): sha(guard)}


def pair(old, case, clean_case, task):
    before = []
    for lead in (32, 16):
        q = old[f'{case}:{lead}']
        assert q['paired_clean'] == clean_case and q['task'] == task and q['lead'] == lead
        clean, plus = (np.array(q['blocks'][k], dtype=np.float64) for k in ('clean', 'ood'))
        assert np.isin(clean[:, 6], (0, 1)).all() and np.isin(plus[:, 6], (0, 1)).all()
        before.append((q, clean, plus, metrics(clean, plus, clean[:, 6] < .5, plus[:, 6] < .5)))
    assert before[0][0]['frame'] + 16 == before[1][0]['frame']
    return before


def med(values):
    return float(np.median(values)) if values else None


def summary(rows):
    stages = {}
    for s in STAGES:
        samples = [r['phases'][s] for r in rows]
        stages[s] = dict(xyz_rms_median=med([r['xyz_rms'] for r in samples]),
                         rotation_rms_median=med([r['rotation_rms'] for r in samples]),
                         early_gripper=sum(r['early_gripper_commands'] for r in samples),
                         missed_gripper=sum(r['missed_gripper_commands'] for r in samples))
    offsets = {}
    for mode, stage in (('start_to_32', 'lead32'), ('start_to_16', 'lead16'), ('lead32_to_16', 'lead16')):
        samples = [r['transfers'][mode] for r in rows]
        base = [r['phases'][stage]['xyz_rms'] for r in rows]
        diff = [x['clipped_error'] - y for x, y in zip(samples, base, strict=True)]
        offsets[mode] = dict(median_cosine=med([p['cosine'] for p in samples if p['cosine'] is not None]),
                             median_paired_rms_change=med(diff), improves=sum(d < -1e-12 for d in diff),
                             worsens=sum(d > 1e-12 for d in diff))
    return dict(cases=len(rows), phases=stages, transfers=offsets)


def run():
    plan = read(PLAN)
    assert all(sha(Path(f)) == h for f, h in plan['sources'].items())
    roi = {r['case_id']: r for r in read(INVENTORY)['rows'] if r['arm'] == 'query_free_wrist_alignment'}
    archived = read(ACTIONS)['rows']
    unique_cases = sorted(set(plan['cases']) | set(plan['cases'].values()))
    cache = {k: first_plan(roi[k]) for k in unique_cases}
    rows = []
    for case, anchor in plan['cases'].items():
        task = roi[case]['task_index']
        assert roi[anchor]['task_index'] == task
        assert roi[anchor]['policy_seed'] == roi[case]['policy_seed']
        a, ga, _ = cache[anchor]
        b, gb, _ = cache[case]
        assert all(ga[key] == gb[key] for key in ('post_warmup_simulator_state_sha256', 'proprio_sha256', 'instruction'))
        assert ga['image_sha256'] != gb['image_sha256']
        start = metrics(a, b, a[:, 6] > 0, b[:, 6] > 0)
        (_, a32, b32, q32), (_, a16, b16, q16) = pair(archived, case, anchor, task)
        transfers = dict(start_to_32=carry(start, a32, b32), start_to_16=carry(start, a16, b16),
                         lead32_to_16=carry(q32, a16, b16))
        rows.append(dict(case=case, task=task, all_policies_failed=case in plan['fixed_failure_cohort'],
                         phases=dict(start=start, lead32=q32, lead16=q16), transfers=transfers))
    assert len(rows) == 40 and sum(r['all_policies_failed'] for r in rows) == 23
    stats = dict(all_cases=summary(rows), common_failures=summary([r for r in rows if r['all_policies_failed']]),
                 at_least_one_succeeds=summary([r for r in rows if not r['all_policies_failed']]))
    write(ROOT / 'completed.json', dict(plan_sha256=sha(PLAN), stats=stats, rows=rows,
          archive_hashes={f: h for _, _, ref in cache.values() for f, h in ref.items()},
          models_updated=0, new_scored_rollouts=0))
    for name, report in stats.items():
        print(name, report, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[cli.parse_args().command]()
