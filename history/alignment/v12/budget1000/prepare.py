"""Admit only the fixed1000 pair after the cost-only durable checkpoint stop."""
import argparse
import json
from pathlib import Path
import subprocess
from v12.launch import sha, digest, gate as parent_gate

BASE = Path(__file__).resolve().parent; EXP = BASE.parent; ROOT = EXP.parents[1]


def read(path): return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--submit', action='store_true'); args = parser.parse_args()
    decision = read(BASE / 'evidence/decision.json')
    assert digest({k: v for k, v in decision.items() if k != 'identity_sha256'}) == decision['identity_sha256']
    assert not decision['decision_uses_validation_values'] and not decision['decision_uses_new_rollout_outcomes']
    assert decision['fixed_checkpoint_step'] == 1000
    parent = parent_gate('smoke'); stop = read(BASE / 'evidence/stop.json')
    assert stop['decision_sha256'] == decision['identity_sha256']
    job = decision['parent_training_job']
    raw = subprocess.run(['sacct', '-j', job, '-X', '-nP', '--format=JobIDRaw,State,ElapsedRaw,ExitCode'], capture_output=True, text=True, check=True, timeout=20).stdout
    record = next(line.split('|') for line in raw.splitlines() if line.startswith(job + '|'))
    assert record[1].startswith('CANCELLED'), record
    actual = int(record[2]); assert actual > 0
    remaining = 18000 - 12096 - actual
    cap = min(3300, ((remaining - 30) // 60) * 60)
    assert cap >= 3000, ('Insufficient conservative budget for both30-case policies', remaining, cap)
    import torch
    torch.set_num_threads(1); assert not torch.cuda.is_initialized()
    paths = [('memory_consistency', ROOT / 'alignment/v8/outputs/full_data2000_attempt0/memory_consistency/seed0'),
             ('action_readout_consistency', EXP / 'outputs/full_data2000_attempt0/action_readout_consistency/seed0')]
    models, metadata, baseline_coverage, baseline_init, baseline_shapes = [], {}, None, None, None
    for mode, out in paths:
        filename = 'step_01000_validation_locked.pt' if mode == 'memory_consistency' else 'step_01000_locked.pt'
        checkpoint = out / filename; value = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert value['step'] == 1000 and value['initialization'] == read(out / 'initialization.json')
        assert all(torch.isfinite(p).all() for p in value['parameters'].values())
        assert all(torch.isfinite(t).all() for state in value['optimizer']['state'].values() for t in state.values() if torch.is_tensor(t))
        shapes = {n: list(p.shape) for n, p in value['parameters'].items()}
        init = {k: value['initialization'][k] for k in ['C0', 'initial_action_and_bridge_sha256']}
        if baseline_coverage is None: baseline_coverage, baseline_init, baseline_shapes = value['coverage'], init, shapes
        else:
            assert value['coverage'] == baseline_coverage and init == baseline_init and shapes == baseline_shapes
        assert value['coverage']['unique_episodes'] == 308
        models.append(dict(mode=mode, training_seed=0, step=1000, checkpoint=str(checkpoint),
            shared_checkpoint=str(checkpoint.resolve()), sha256=sha(checkpoint)))
        validation = read(out / 'validation_01000.json')
        metadata[mode] = dict(episodes=value['coverage']['unique_episodes'], windows=value['coverage']['unique_windows'],
            mean_action_loss=validation['mean_action_loss'], mean_augmented_action_loss=validation['mean_augmented_action_loss'],
            mean_alignment_loss=validation['mean_alignment_loss'], fixed_validation_samples=[r['sample'] for r in validation['samples']])
    assert metadata['memory_consistency']['fixed_validation_samples'] == metadata['action_readout_consistency']['fixed_validation_samples']
    cases = decision['cases']; assert cases == parent['evaluation_fallback30'] and len(cases) == 30
    sources = dict(parent['sources'])
    for p in list(BASE.glob('*.py')) + list(BASE.glob('*.sbatch')): sources[str(p.relative_to(ROOT))] = sha(p)
    sources['alignment/v7/evaluate.py'] = sha(ROOT / 'alignment/v7/evaluate.py')
    evidence = [BASE / 'evidence/decision.json', BASE / 'evidence/stop.json', EXP / 'evidence/smoke_plan.json',
                EXP / 'evidence/pilot_admission.json', EXP / 'evidence/live_cost_0099.json']
    plan = dict(models=models, cases=cases, trials_per_model=30, max_new_rollouts=60, matched_training_steps=1000,
        original_parent2000_completed=False, parent_training_accounting=raw, parent_training_actual_GPU_seconds=actual,
        previous_completed_GPU_seconds=12096, max_GPU_seconds=cap, maximum_cohort_GPU_seconds=12096 + actual + cap,
        sources=sources, evidence_sha256={str(p.relative_to(ROOT)): sha(p) for p in evidence},
        matched_initialization=baseline_init, CPU_finite_optimizer_parameter_and_coverage_checks=True,
        matched_coverage=baseline_coverage, validation_metadata=metadata,
        case_selection='exact pre-GPU metadata-only30 fallback,10clean+20OOD,all10tasks',
        checkpoint_selection='cost-only fixed1000 midpoint, never based on validation/rollout scores',
        role='new paired single-seed development; neither formal nor full LIBERO-Plus', no_teacher_inference=True)
    assert plan['maximum_cohort_GPU_seconds'] <= 18000 and not torch.cuda.is_initialized()
    plan['identity_sha256'] = digest(plan)
    target = BASE / 'evidence/control1000_plan.json'; assert not target.exists(); target.write_text(json.dumps(plan, indent=2) + '\n')
    if args.submit:
        path = BASE / 'evidence/evaluation_job.json'; assert not path.exists()
        limit = f'{cap // 3600:02d}:{cap % 3600 // 60:02d}:00'
        response = subprocess.run(['sbatch', '--parsable', '--time=' + limit, str(BASE / 'evaluate.sbatch')], capture_output=True, text=True, check=True, timeout=20).stdout.strip()
        handle = response.split(';')[0]; assert handle.isdigit()
        info = dict(job_id=handle, state='submitted_not_completed', plan_sha256=plan['identity_sha256'], max_new_rollouts=60)
        path.write_text(json.dumps(info, indent=2) + '\n')
        reply = subprocess.run(['sbatch', '--parsable', '--dependency=afterany:' + handle, str(BASE / 'report.sbatch')], capture_output=True, text=True, check=True, timeout=20).stdout.strip()
        info['CPU_summary_job'] = reply.split(';')[0]; path.write_text(json.dumps(info, indent=2) + '\n')
        print(json.dumps(info), flush=True)
    else:
        print(json.dumps(dict(locked=True, cap_seconds=cap, maximum_GPU_seconds=plan['maximum_cohort_GPU_seconds'])), flush=True)


if __name__ == '__main__': main()
