"""All-task paired effects, with descriptive task-cluster uncertainty."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import numpy as np
from v11.evaluation import analyze

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
PLAN = BASE / 'diagnostics/analysis_protocol.json'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan():
    value = json.loads(PLAN.read_text())
    assert analyze.digest({k: v for k, v in value.items() if k != 'identity_sha256'}) == value['identity_sha256']
    for path, expected in value['source_sha256'].items(): assert sha(ROOT / path) == expected, path
    return value


def effect(records, kind, config):
    selected = [r for r in records if r['suite'] == kind] if kind in ['clean', 'plus'] else [r for r in records if r['category'] == kind]
    assert len(selected) == (30 if kind == 'plus' else 10)
    assert all(r['paired'] for r in selected)
    task_ids = sorted({r['task_index'] for r in selected})
    assert task_ids == list(range(10))
    per_task = []; flips = []
    for task in task_ids:
        subset = [r for r in selected if r['task_index'] == task]
        expected = 3 if kind == 'plus' else 1
        assert len(subset) == expected
        control = sum(r['control_success'] for r in subset)
        method = sum(r['method_success'] for r in subset)
        per_task.append(dict(task_index=task, control_successes=control,
                             method_successes=method, trials=expected, delta=(method-control)/expected))
        for r in subset:
            if r['comparison'] in ['gain', 'loss']:
                flips.append({k: r[k] for k in ['case_id', 'task_index', 'suite', 'category', 'comparison']})
    deltas = np.array([r['delta'] for r in per_task], dtype=np.float64)
    # Local RNG never touches policy RNG, and tasks remain whole clusters.
    rng = np.random.default_rng(config['bootstrap_seed'])
    indices = rng.integers(0, len(task_ids), size=(config['bootstrap_replicates'], len(task_ids)))
    bootstrap = deltas[indices].mean(axis=1)
    low, high = np.quantile(bootstrap, [.025, .975], method='linear')
    loo = [(deltas.sum()-deltas[i])/(len(deltas)-1) for i in range(len(deltas))]
    wins = sum(r['comparison'] == 'gain' for r in selected)
    losses = sum(r['comparison'] == 'loss' for r in selected)
    control = sum(r['control_success'] for r in selected); method = sum(r['method_success'] for r in selected)
    assert wins-losses == method-control
    assert abs(float(deltas.mean()) - (method-control)/len(selected)) < 1e-12
    return dict(group=kind, trials=len(selected), control_successes=control, method_successes=method,
        delta_percentage_points=100*float(deltas.mean()), gains=wins, losses=losses,
        both_success=sum(r['comparison'] == 'both_success' for r in selected),
        both_failure=sum(r['comparison'] == 'both_failure' for r in selected),
        task_cluster_bootstrap95_percentage_points=[100*float(low), 100*float(high)],
        leave_one_task_out_delta_range_percentage_points=[100*min(loo), 100*max(loo)],
        tasks_improved=int((deltas>0).sum()), tasks_worsened=int((deltas<0).sum()),
        tasks_tied=int((deltas==0).sum()), per_task=per_task, all_flips=flips)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--historical-controls', action='store_true')
    args = parser.parse_args(); config = plan()
    cases, rows, pairs, states, hashes = analyze.collect()
    assert analyze.digest(cases) == config['cases_sha256']
    comparisons = [('Self_consistency', 'Augmentation_only')] if args.historical_controls else [
        ('Theia_augmented', 'Augmentation_only'), ('Theia_augmented', 'Self_consistency')]
    if not args.historical_controls:
        new = [r for r in rows if r['model'] == 'Theia_augmented']
        assert len(new) == 40 and all(r['status'] == 'completed' for r in new), 'Wait for all fixed new40; never analyze a favorable subset'
    results = []
    for method, control in comparisons:
        chosen = [r for r in pairs if r['method'] == method and r['control'] == control]
        assert len(chosen) == 40 and all(r['paired'] for r in chosen)
        groups = [effect(chosen, kind, config) for kind in config['groups']]
        results.append(dict(method=method, control=control, groups=groups))
    label = 'historical_control_check' if args.historical_controls else 'completed40_paired_effects'
    out = BASE / 'diagnostics' / label; out.mkdir(exist_ok=True)
    proof = dict(status='completed_existing_control_analysis' if args.historical_controls else 'completed_new40_paired_analysis',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=config['identity_sha256'], training_seed=0, comparisons=results,
        bootstrap_replicates=config['bootstrap_replicates'], bootstrap_seed=config['bootstrap_seed'],
        scope=config['scope'], inferential_limitations=config['limitations'],
        actual_source_sha256={str(Path(__file__).relative_to(ROOT)): sha(__file__)},
        input_metadata_sha256=hashes, GPU_computation=False,
        new_rollouts_executed_by_analysis=0)
    (out / 'paired_effects.json').write_text(json.dumps(proof, indent=2)+'\n')
    lines = ['# Paired effects with task-level diagnostics', '',
        'Seed0, ten fixed exposed-development tasks. All clean/OOD cases are retained. No training, simulation, teacher forward or checkpoint selection occurs here.', '',
        '|Method / control|Group|Method|Control|Gains / losses|Delta (pp)|Task-cluster 95% interval (pp)|',
        '|---|---|---:|---:|---:|---:|---:|']
    for comparison in results:
        for group in comparison['groups']:
            low, high = group['task_cluster_bootstrap95_percentage_points']
            lines.append(f"|{comparison['method']} / {comparison['control']}|{group['group']}|{group['method_successes']}/{group['trials']}|{group['control_successes']}/{group['trials']}|{group['gains']} / {group['losses']}|{group['delta_percentage_points']:+.2f}|[{low:+.2f}, {high:+.2f}]|")
    lines += ['', 'These are descriptive resampling intervals for these ten task clusters, not confidence bounds for unseen perturbations, training seeds or the complete benchmark. A positive interval alone cannot establish the goal. Clean retention, absolute OOD success, all task/perturbation effects and independent confirmation still matter.',
        'The three OOD trials from one task are never treated as three independent tasks. Physical starting state and RNG rules were paired; later states naturally diverge.',
        'Theia versus self-consistency also differs in target space, cosine versus memory MSE, projector and training teacher cost. Do not interpret it as a single-loss causal comparison.', '', '## Every paired flip', '']
    for comparison in results:
        lines.append(f"{comparison['method']} versus {comparison['control']}:")
        for group in comparison['groups'][:2]:
            for flip in group['all_flips']:
                lines.append(f"- {flip['case_id']}: task{flip['task_index']}, {flip['category']}, {flip['comparison']}.")
    (out / 'paired_effects.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=proof['status'], report=str(out/'paired_effects.md'), comparisons=results)))


if __name__ == '__main__': main()
