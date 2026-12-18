import argparse
import os
import subprocess
import sys

from .common import HERE, SETTINGS, completed, gate, read, sha, write_new


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qualification', action='store_true')
    parser.add_argument('--setting', choices=SETTINGS)
    args = parser.parse_args()
    assert args.qualification != bool(args.setting)
    plan = gate()
    if args.qualification:
        ids = plan['qualification']
    else:
        proof = read(HERE / 'evidence/qualification_admission.json')
        assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
        completed(proof['CPU_job'])
        ids = [c['id'] for c in plan['cases'] if c['setting'] == args.setting]
    reused = []
    for identity in ids:
        case = next(c for c in plan['cases'] if c['id'] == identity)
        path = HERE / 'outputs' / case['setting'] / case['case_id'] / 'result.json'
        if path.exists():
            assert not args.qualification and identity in plan['qualification']
            assert sha(path) == proof['results'][identity]
            assert read(path)['state'] == 'completed_CPU_saved_command_replay'
            reused.append(identity)
        else:
            subprocess.run([sys.executable, '-u', '-m', 'v28.revision1.replay', '--case', identity], check=True)
    gate()
    name = 'qualification_job.json' if args.qualification else args.setting + '_job.json'
    write_new(HERE / 'evidence' / name, dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], completed_case_ids=ids, reused_qualification_cases=reused,
        new_GPU_jobs=0, new_policy_calls=0, new_training_updates=0))


if __name__ == '__main__':
    main()
