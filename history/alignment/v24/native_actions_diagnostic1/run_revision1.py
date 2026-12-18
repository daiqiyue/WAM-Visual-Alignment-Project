"""Post hoc CPU-only first-chunk diagnosis, with a separate frozen-input prepare step."""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
SETTINGS = ['background_aug', 'uniform_memory', 'velocity_memory']
FILES = ['metadata.json', 'first_input.json', 'reset.json',
         'initial_sim_state.npy', 'actions.npy', 'action_trace.jsonl']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_new(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2)


def prepare():
    storage = read(ROOT / 'alignment/v6/storage.json')
    destination = Path(storage['assets_root']) / 'diagnostics/v24_native_actions_diagnostic1_revision1'
    destination.mkdir(parents=True, exist_ok=False)
    (HERE / 'evidence_revision1').symlink_to(destination)
    summary = read(BASE / 'evaluation/summary.json')
    assert summary['new_valid_trials'] == 40 and summary['reused_valid_trials'] == 80
    rows = list(csv.DictReader((BASE / 'evaluation/by_case.csv').open()))
    assert len(rows) == 120 and {r['setting'] for r in rows} == set(SETTINGS)
    sources = {str(p.resolve()): sha(p) for p in [Path(__file__),
               BASE / 'evaluation/summary.json', BASE / 'evaluation/by_case.csv',
               ROOT / 'phase1/scripts/run_diagnostic.py', ROOT / 'alignment/scripts/evaluate_plus.py']}
    for r in rows:
        parent = Path(r['metadata']).parent
        for name in FILES:
            p = parent / name
            assert p.is_file(), str(p)
            sources[str(p.resolve())] = sha(p)
    plan = dict(created_UTC=stamp(), state='planned_numeric_actions_not_inspected',
        selection='All30 OOD cases and task-matched clean case, for all3 settings; no outcome filtering',
        timing='Post hoc after v24 outcomes and sparse images were viewed; metrics fixed before numeric action analysis',
        settings=SETTINGS, planned_pairs=90, rows=rows, sources=sources,
        eligibility=['exact initial simulator array', 'exact nonempty proprio hash',
                     'exact instruction and base task', 'counter/cache/RNG reset',
                     'first-chunk video7/action8 RNG rules', 'all recorded commands finite, metadata-length,7D with thresholded gripper plus/minus1'],
        metrics=['MSE first8x7 recorded commands', 'MSE xyz0:3', 'MSE rotation3:6',
                 'MSE gripper6', 'max absolute difference'],
        units='Recorded robot control-command units; no changed normalization or claim about physical joint displacement',
        unavailable='Retain every ineligible pair with reasons and empty metrics; never relax physics pairing after results',
        scope='First chunk only: initial state is paired; subsequent rollout states diverge. Not convergence, action quality or causal robustness proof.',
        revision_reason='Original failed plan incorrectly equated raw pre-threshold chunk hash with saved post-threshold commands; no pair metric had been computed. Failed code/plan/error retained.',
        raw_prediction_hash_reproduction='unavailable after known lossy gripper threshold; not a policy error',
        original_failed_plan_sha256=read(HERE / 'evidence/plan.json')['identity_sha256'],
        new_GPU_jobs=0, new_rollouts=0, optimizer_updates=0, goal_achieved=False)
    plan['identity_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    write_new(HERE / 'evidence_revision1/plan.json', plan)
    print(json.dumps({k: plan[k] for k in ['state', 'identity_sha256', 'planned_pairs']}))


def analyze():
    import numpy as np
    plan = read(HERE / 'evidence_revision1/plan.json')
    assert all(sha(p) == h for p, h in plan['sources'].items())
    rows = {(r['setting'], r['case_id']): r for r in plan['rows']}
    cache = {}
    for key, row in rows.items():
        p = Path(row['metadata']).parent
        a = np.load(p / 'actions.npy', allow_pickle=False)
        first = read(p / 'first_input.json'); reset = read(p / 'reset.json')
        trace = json.loads((p / 'action_trace.jsonl').read_text().splitlines()[0])
        assert a.ndim == 2 and a.shape[1] == 7 and len(a) >= 8 and np.isfinite(a).all()
        meta = read(p / 'metadata.json')
        assert len(a) == meta['steps'] and meta['status'] == 'completed'
        assert np.isin(a[:, 6], [-1., 1.]).all()
        assert trace['shape'] == [8, 7] and trace['all_finite']
        assert len(trace['action_sha256']) == 64
        valid_reset = all(reset[k] == v for k, v in
            {'counter': 0, 'action_chunk_index': 0, 'reference_cache_entries_after': 0, 'RNG_seed': 7}.items())
        valid_seeds = all(trace[k] == v for k, v in
            {'chunk': 0, 'counter_before': 0, 'video_seed': 7, 'action_seed': 8}.items())
        cache[key] = dict(actions=a[:8].astype(np.float64), first=first,
            physics=np.load(p / 'initial_sim_state.npy', allow_pickle=False),
            reset_ok=valid_reset, seeds_ok=valid_seeds, raw_pre_threshold_chunk0_sha256=trace['action_sha256'])
    output = []
    for setting in SETTINGS:
        for case in sorted(k[1] for k in rows if k[0] == setting and k[1].startswith('plus_')):
            row = rows[setting, case]
            clean_id = f"clean_case{int(row['task_index']):03d}"
            clean_row = rows[setting, clean_id]
            aug, clean = cache[setting, case], cache[setting, clean_id]
            checks = dict(initial_physics_exact=np.array_equal(aug['physics'], clean['physics']),
                initial_proprio_exact=bool(aug['first'].get('proprio_sha256')) and
                    aug['first']['proprio_sha256'] == clean['first'].get('proprio_sha256'),
                task_instruction_exact=aug['first']['instruction'] == clean['first']['instruction'] and
                    row['base_task_name'] == clean_row['base_task_name'],
                reset_exact=aug['reset_ok'] and clean['reset_ok'],
                seed_rules_exact=aug['seeds_ok'] and clean['seeds_ok'])
            eligible = all(checks.values())
            result = dict(setting=setting, case_id=case, clean_case_id=clean_id,
                task_index=int(row['task_index']), category=row['category'],
                eligible=eligible, unavailable_reason=';'.join(k for k, v in checks.items() if not v),
                OOD_success=row['success'], clean_success=clean_row['success'], **checks,
                mse_all=None, mse_xyz=None, mse_rotation=None, mse_gripper=None, max_abs=None)
            if eligible:
                delta = aug['actions'] - clean['actions']
                result.update(mse_all=float(np.mean(delta ** 2)), mse_xyz=float(np.mean(delta[:, :3] ** 2)),
                    mse_rotation=float(np.mean(delta[:, 3:6] ** 2)), mse_gripper=float(np.mean(delta[:, 6] ** 2)),
                    max_abs=float(np.max(np.abs(delta))))
            output.append(result)
    assert len(output) == plan['planned_pairs'] == 90
    aggregates = []
    categories = sorted({r['category'] for r in output})
    for setting in SETTINGS:
        for group in ['OOD'] + categories:
            rr = [r for r in output if r['setting'] == setting and
                  (group == 'OOD' or r['category'] == group)]
            good = [r for r in rr if r['eligible']]
            aggregates.append(dict(setting=setting, group=group, planned=len(rr), eligible=len(good),
                mean_MSE=float(np.mean([r['mse_all'] for r in good])) if good else None,
                median_MSE=float(np.median([r['mse_all'] for r in good])) if good else None))
    matched = []
    by_key = {(r['setting'], r['case_id']): r for r in output}
    for control in SETTINGS[:2]:
        comparisons = [(by_key[control, r['case_id']], r) for r in output
                       if r['setting'] == 'velocity_memory' and r['eligible'] and by_key[control, r['case_id']]['eligible']]
        matched.append(dict(control=control, pairs=len(comparisons),
            lower_first_chunk_MSE=sum(n['mse_all'] < c['mse_all'] for c, n in comparisons),
            higher_first_chunk_MSE=sum(n['mse_all'] > c['mse_all'] for c, n in comparisons),
            identical_first_chunk_MSE=sum(n['mse_all'] == c['mse_all'] for c, n in comparisons)))
    assert all(sha(p) == h for p, h in plan['sources'].items())
    with (HERE / 'evidence_revision1/per_case.csv').open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(output[0])); w.writeheader(); w.writerows(output)
    value = dict(state='completed_CPU_only_existing_actions', checked_UTC=stamp(),
        plan_sha256=plan['identity_sha256'], pairs=90, eligible_pairs=sum(r['eligible'] for r in output),
        all120_saved_command_arrays_validated=True,
        raw_prediction_hash_reproduction=plan['raw_prediction_hash_reproduction'],
        revision_reason=plan['revision_reason'], aggregates=aggregates, matched_counts=matched,
        source_inputs_unchanged=True, new_GPU_jobs=0, new_rollouts=0, optimizer_updates=0,
        scope=plan['scope'], goal_achieved=False)
    write_new(HERE / 'evidence_revision1/summary.json', value)
    lines = ['# Existing native first-chunk executed-command diagnosis: revision1', '', plan['timing'], '', plan['scope'], '',
             '| Setting | Group | Eligible/planned | Mean recorded-command MSE | Median |',
             '|---|---|---:|---:|---:|']
    for r in aggregates:
        lines.append(f"| {r['setting']} | {r['group']} | {r['eligible']}/{r['planned']} | {r['mean_MSE']} | {r['median_MSE']} |")
    lines += ['', 'Revision: ' + plan['revision_reason'], '', 'Raw prediction hash: ' + plan['raw_prediction_hash_reproduction'], '', 'Units: ' + plan['units'], '', 'Lower initial clean/OOD command difference is not a success-rate benefit or an action-quality measure. Later task phases are not covered. Every pair, including ineligible pairs, is retained in per_case.csv.', '',
              'No new GPU job, rollout, model update, teacher or normalization change. Plan and complete input hashes were locked before numeric action inspection. This remains a post hoc development diagnosis.', '']
    with (HERE / 'evidence_revision1/report.md').open('x') as f:
        f.write('\n'.join(lines))
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'analyze'])
    stage = parser.parse_args().stage
    prepare() if stage == 'prepare' else analyze()
