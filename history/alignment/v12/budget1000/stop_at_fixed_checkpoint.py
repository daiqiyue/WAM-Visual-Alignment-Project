"""Stop only our existing training after the preselected1000 save is durable."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

BASE = Path(__file__).resolve().parent; EXP = BASE.parent; ROOT = EXP.parents[1]


def main():
    decision = json.loads((BASE / 'evidence/decision.json').read_text())
    assert decision['fixed_checkpoint_step'] == 1000 and decision['cohort_GPU_cap_seconds'] == 18000
    assert not decision['decision_uses_validation_values'] and not decision['decision_uses_new_rollout_outcomes']
    out = EXP / 'outputs/full_data2000_attempt0/action_readout_consistency/seed0'
    checkpoint = out / 'step_01000_locked.pt'; validation = out / 'validation_01000.json'
    deadline = time.monotonic() + 540
    while not (checkpoint.is_file() and validation.is_file()):
        assert time.monotonic() < deadline, 'Fixed checkpoint not yet available; no cancellation performed'
        if (EXP / 'evidence/approved_budget_increase.json').exists():
            print('Explicit budget-approval record found; no fallback cancellation performed', flush=True); return
        time.sleep(5)
    if (EXP / 'evidence/approved_budget_increase.json').exists():
        print('Explicit budget-approval record found; no fallback cancellation performed', flush=True); return
    plan = json.loads((EXP / 'evidence/smoke_plan.json').read_text())
    for name, digest in plan['sources'].items(): assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    # Neither validation numbers nor policy outcomes select this step or cases.
    assert checkpoint.stat().st_size > 1000000
    raw = subprocess.run(['scontrol', 'show', 'job', '-o', decision['parent_training_job']], capture_output=True, text=True, check=True, timeout=20).stdout
    fields = dict(s.split('=', 1) for s in raw.split() if '=' in s)
    assert fields['JobState'] == 'RUNNING' and fields['JobName'] == 'v12-action-visual-read2000'
    assert fields['UserId'].startswith('researcher(')
    proof = dict(state='budget_stop_requested_after_durable_fixed1000', checkpoint=str(checkpoint.resolve()),
        checkpoint_bytes=checkpoint.stat().st_size, decision_sha256=decision['identity_sha256'],
        original_parent_plan2000_not_complete=True, scontrol_before_stop=fields,
        no_validation_or_rollout_value_selected=True, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    target = BASE / 'evidence/stop.json'; assert not target.exists()
    target.write_text(json.dumps(proof, indent=2) + '\n')
    subprocess.run(['scancel', decision['parent_original_CPU_gate']], check=True, timeout=20)
    subprocess.run(['scancel', decision['parent_training_job']], check=True, timeout=20)
    print(json.dumps(proof), flush=True)


if __name__ == '__main__': main()
