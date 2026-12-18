"""Admit an actual terminal GPU validation job; no new training or rollout."""
import argparse
import datetime
import json
import os
from .offline_common import SETTINGS, HERE, gate, output, completed, read, original


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    parser = argparse.ArgumentParser()
    parser.add_argument('--setting', choices=SETTINGS, required=True)
    args = parser.parse_args()
    plan, model, _ = gate(args.setting)
    jobs = read(HERE / f'offline_{args.setting}_jobs.json')
    account = completed(jobs['GPU_job'])
    destination = output(args.setting)
    result = read(destination / 'GPU_result.json')
    assert result['passed'] and result['GPU_job'] == jobs['GPU_job']
    assert read(destination/'status.json')['state'] == 'completed_GPU_computation_CPU_admission_pending'
    assert result['plan_sha256'] == plan['identity_sha256'] and result['checkpoint_sha256'] == model['sha256']
    assert result['original20_scalar_parity']['passed'] and result['trainable_tensors'] == 336
    assert result['restored_parameters_exact_and_unchanged_after_validation']
    assert result['RNG_modes_hooks_and_parameter_identity_version_unchanged']
    assert original.sha(result['metrics_path']) == result['metrics_sha256']
    assert result['windows'] == 142 and result['episodes'] == 71
    proof = dict(passed=True, status='completed_CPU_admitted142_offline_validation_not_control',
        CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        setting=args.setting, plan_sha256=plan['identity_sha256'], checkpoint_sha256=model['sha256'],
        GPU_job=account['job_id'], allocated_GPU_seconds=account['allocated_seconds'],
        GPU_result_sha256=original.sha(destination/'GPU_result.json'), original20_all_existing_scalars_exact=True,
        windows=142, episodes=71, aggregates=result['aggregates'],
        new_training_updates=0, new_policy_rollouts=0, success_rate=None, goal_achieved=False,
        cost_scope='separate validation71-model cohort; add once to model cohort and native-data1001sec')
    with (HERE / f'offline_{args.setting}_admission.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
