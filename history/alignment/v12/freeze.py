"""Freeze one hypothesis and metadata-only evaluation alternatives before GPU work."""
import datetime
import json
from pathlib import Path
from .launch import BASE, ROOT, sha, digest


def main():
    path = BASE / 'evidence/smoke_plan.json'; assert not path.exists()
    proof = BASE / 'evidence/cpu_native.json'
    native = json.loads(proof.read_text())
    assert native['status'] == 'passed_actual_native_head_CPU' and not native['CUDA_initialized']
    for name, expected in native['source_sha256'].items(): assert sha(ROOT / name) == expected
    parent = json.loads((ROOT / 'alignment/v11/evidence/smoke_plan.json').read_text())
    sources = dict(parent['sources'])
    for name, expected in sources.items(): assert sha(ROOT / name) == expected, name
    for p in list(BASE.glob('*.py')) + list(BASE.glob('*.sbatch')):
        sources[str(p.relative_to(ROOT))] = sha(p)
    cases = parent['evaluation_cases']
    assert len(cases) == 40
    categories = sorted({c['category'] for c in cases if c['suite'] != 'clean'})
    assert len(categories) == 3
    fallback = [c for c in cases if c['suite'] == 'clean' or c['category'] != categories[c['task_index'] % 3]]
    assert len(fallback) == 30
    assert all(sum(c['task_index'] == task for c in fallback) == 3 for task in range(10))
    proofs = [proof, ROOT / 'alignment/v11/control_completed_findings.md', ROOT / 'alignment/v8/completed_findings.md',
              ROOT / 'alignment/reviews/20261108_completed/review.json',
              ROOT / 'alignment/reviews/20261108_completed/scheduler_accounting.txt']
    plan = dict(status='locked_before_v12_GPU_smoke', created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        seed=0, updates={'smoke': 16, 'full': 2000}, labels={'smoke': 'smoke16_attempt0', 'full': 'full_data2000_attempt0'},
        modes=['action_readout_consistency'], prior_cohort_GPU_seconds=11737, cohort_max_GPU_seconds=18000,
        GPU_caps_seconds={'smoke': 720, 'training': 4200, 'evaluation': 1680},
        admission='smoke only; full training/evaluation require actual smoke cost and measured throughput',
        control_reference={**parent['control_reference'], 'initial_validation': 'alignment/v8/outputs/full_data2000_attempt0/augmentation_only/seed0/validation_00000.json'},
        hypothesis='Move v8 normalized-MSE alignment from video memory to eight actual action-conditioned visual readouts',
        auxiliary_site='native cross blocks0,2,..14, after attention output projection/native dropout, before residual add',
        auxiliary_tokens='trailing8 action tokens, excluding prepended original state token; no position changes',
        target='stop-gradient clean student readout under same original FM noisy-action input/time',
        same_as_v8=['C0 initialization', 'augmentation', 'half clean/half augmented FM', 'clean video FM',
                    'head/bridge architecture and freeze', 'video/action LoRA', 'sampler', 'LR1e-5', 'relative MSE formula', 'weight0.1'],
        intended_differences=['alignment representation space', 'direct auxiliary gradients into action attention LoRA'],
        no_new_teacher_or_projector=True, inherit_smoke_or_previous_trained_weights=False,
        validation_steps=[0, 1000, 2000], evaluation_cases=cases, evaluation_fallback30=fallback,
        evaluation_selection='Prefer40; choose30 only if required by actual cost before any new outcome. Sorted category cyclic omission task_index%3; all10 tasks retained.',
        evaluation_caps_seconds={'40': 1680, '30': 1320},
        reserved140_and_v3_final='not run or used for selection',
        proof_sha256={str(p.relative_to(ROOT)): sha(p) for p in proofs}, sources=sources)
    plan['identity_sha256'] = digest(plan)
    path.write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps({'plan': plan['identity_sha256'], 'frozen_sources': len(sources), 'CPU_proof': native['status'],
                      'full_training_admitted': False, 'new_rollouts': 0}))


if __name__ == '__main__': main()
