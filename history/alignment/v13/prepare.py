"""CPU preparation from measured initial gradients; does not authorize GPU work."""
import ast
import datetime
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def main():
    destination = BASE / 'evidence/plan.json'
    assert not destination.exists(), 'Keep the fixed coefficient and protocol'
    parent = ROOT / 'alignment/v12/budget1000'
    previous = json.loads((parent / 'evidence/control1000_plan.json').read_text())
    proof = json.loads((parent / 'evidence/closedloop_summary.json').read_text())
    assert proof['valid_new_trials'] == 60 and proof['paired_starts_verified'] == 30
    gradients = parent / 'post_analysis/gradient_dose.json'
    measured = json.loads(gradients.read_text())
    ratios = measured['first_step_H17_aux_to_half_action_gradient_ratio']
    weight = .1 * ratios['memory'] / ratios['readout']
    assert abs(weight - 0.00015734272222998343) < 1e-16
    sources = dict(previous['sources'])
    for p in list(BASE.glob('*.py')) + list(BASE.glob('*.sbatch')):
        if p.suffix == '.py': ast.parse(p.read_text(), filename=str(p))
        sources[str(p.relative_to(ROOT))] = sha(p)
    assert all(sha(ROOT / n) == h for n, h in sources.items())
    evidence = [gradients, parent / 'evidence/closedloop_summary.json', parent / 'post_analysis_retry/paired_findings.json']
    plan = dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        status='CPU_prepared_GPU_not_authorized', seed=0, coefficient=weight,
        selection='one coefficient determined only by measured initial H17 gradient norm, not rollout score',
        differences_from_v12=['alignment coefficient only'],
        updates={'smoke': 16, 'full': 1000}, labels={'smoke': 'smoke16_attempt0', 'full': 'full1000_attempt0'},
        initialization='independent original C0, never previous trained checkpoint or smoke weights',
        mode='action_readout_consistency', training_split='unchanged LIBERO10 episode split',
        validation_steps=[0, 500, 1000], checkpoint_selection='fixed1000, no score selection',
        expected_initial_H17_gradient_ratio=ratios['memory'],
        reference_initialization='alignment/v8/outputs/full_data2000_attempt0/memory_consistency/seed0/initialization.json',
        reference_initial_validation='alignment/v12/outputs/full_data2000_attempt0/action_readout_consistency/seed0/validation_00000.json',
        cases=previous['cases'], max_new_rollouts=30, references=previous['models'],
        reference_protocol_sha256=previous['identity_sha256'],
        sources=sources, evidence_sha256={str(p.relative_to(ROOT)): sha(p) for p in evidence},
        previous_actual_cohort_GPU_seconds=17944, requested_additional_GPU_seconds=7200,
        GPU_caps_seconds={'smoke': 600, 'training': 3300, 'evaluation': 2400},
        scheduler_and_failure_reserve_seconds=900,
        no_new_teacher_or_head=True, no_formal_or_reserved_access=True,
        limitations='Only initial H17 norm is calibrated; action-head gradients, directions and later norms remain different.')
    assert sum(plan['GPU_caps_seconds'].values()) + plan['scheduler_and_failure_reserve_seconds'] == 7200
    plan['identity_sha256'] = digest(plan)
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps(dict(status=plan['status'], coefficient=weight, sources=len(sources), plan=plan['identity_sha256'])))


if __name__ == '__main__': main()
