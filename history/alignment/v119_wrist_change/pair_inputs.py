"""Resolve same-update locked weights without substituting selected policies."""
from argparse import ArgumentParser
from pathlib import Path

from v33.common import digest, now, sha, write
from v110_key_selected_evaluation.common import checked_plan as native_protocol
from v117_wrist_spatial import production as uniform

from .production import ASSETS, BASE, PLAN, checked_plan


CASE_LOCK = BASE/'evaluation_cases_lock.json'


def checked_cases():
    lock = uniform.read(CASE_LOCK)
    assert lock['identity_sha256'] == digest({k: v for k, v in lock.items() if k != 'identity_sha256'})
    assert sha(lock['protocol_path']) == lock['protocol_sha256']
    _, protocol = native_protocol()
    assert uniform.read(Path(lock['protocol_path'])) == protocol
    assert lock['identity_reference'] == protocol['identity_sha256']
    assert lock['case_ids'] == [case['case_id'] for case in protocol['cases']]
    return lock, protocol


def payload(model_root, checkpoint, step):
    assert checkpoint['role'] == 'milestone' and checkpoint['step'] == step
    cp = checkpoint['receipt']
    disk = Path(cp['path']).resolve()
    assert disk.is_relative_to(model_root.resolve()) and disk.stat().st_size == cp['bytes']
    assert cp['exact_training_resume_available'] and not cp['tensor_or_optimizer_precision_changed']
    assert sha(disk) == cp['sha256']
    return cp


def inspect(step):
    lock, protocol = checked_cases()
    assert step in lock['matched_checkpoint_steps']
    state = dict(utc=now(), step=step, cases=lock['category_counts'], files={}, missing=[], new_rollouts=0,
                 protocol_sha256=protocol['identity_sha256'])
    control_plan = uniform.checked_plan()
    control_evidence = list(uniform.BASE.glob(f'RUN_*/milestone_{step:05d}_receipt.json'))
    assert len(control_evidence)<=1, 'Multiple uniform milestones require explicit adjudication.'
    if control_evidence:
        file = control_evidence[0]
        checkpoint = uniform.read(file)
        assert checkpoint['parameters_optimizer_RNG_exact'] and checkpoint['physical_actions_exact']
        state['files']['uniform_wrist'] = dict(checkpoint=payload(uniform.ASSETS, checkpoint, step),
             receipt_sha256=sha(file), training_plan_sha256=control_plan['identity_sha256'],
             independently_verified_full_fit=(uniform.BASE/'production_verified.json').is_file())
    else:
        state['missing'].append('uniform_wrist_fixed_step_checkpoint')
    verified = BASE/f'verified_{step:05d}.json'
    if verified.is_file():
        plan = checked_plan()
        stage = BASE/f'stage_{step:05d}.json'
        result = uniform.read(stage)
        proof = uniform.read(verified)
        assert proof['updates']==step and proof['receipt_sha256']==sha(stage)
        assert proof['plan_sha256']==result['plan_sha256']==plan['identity_sha256']
        assert result['checkpoint']['exact_optimizer_rng_parameter_restore'] and result['checkpoint']['exact_actions_after_restore']
        cp = payload(ASSETS, result['checkpoint'], step)
        assert cp == proof['checkpoint']
        state['files']['change_weighted_wrist'] = dict(checkpoint=cp, receipt_sha256=sha(verified),
             training_plan_sha256=plan['identity_sha256'], independently_verified_fixed_fit=True)
    else:
        state['missing'].append('weighted_wrist_fixed_step_independent_training_proof')
    if PLAN.is_file():
        plan = checked_plan()
        assert plan['uniform_plan_sha256']==control_plan['identity_sha256']
    state['status'] = 'pending_exact_checkpoints' if state['missing'] else 'exact_checkpoint_pair_available_pending_evaluation_capacity'
    return state


if __name__ == '__main__':
    a = ArgumentParser()
    a.add_argument('step', type=int, choices=(5000, 20000))
    step = a.parse_args().step
    result = inspect(step)
    write(BASE/f'eval_inputs_{step:05d}.json', result)
    print(result['status'], result['missing'], flush=True)
