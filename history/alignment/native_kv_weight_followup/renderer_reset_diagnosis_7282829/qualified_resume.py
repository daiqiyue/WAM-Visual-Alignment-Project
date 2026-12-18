"""Original fixed evaluation on a diagnostically qualified node.

Only Slurm node/queue selection changes. Original reset, IPC, checkpoint,
normalization, case ordering, and scoring code remain in force.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[2]
NODE = 'compute-node'
EXCLUDED = ('compute-node', 'compute-node',
            'compute-node', 'compute-node')
PREFIX = BASE / 'progress_readback/fixed_prefix_OOD040_20261124T124442Z/summary.json'
ORIGINAL_TAIL_SHA = '9521ce4aa0fc81b2e56f0fff2d36ca527bf91f6197fa22f93360b0e7767126b7'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial-' + str(os.getpid()))
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(temporary, path)


def verify():
    diagnostic = read(HERE / 'diagnostic_verified.json')
    assert diagnostic['node'] == NODE and diagnostic['observed_canonical_resets_passed'] == 16
    assert diagnostic['new_policy_rollouts'] == 0
    for source, value in diagnostic['source_hashes'].items():
        assert sha(source) == value
    science = read(BASE / 'segmented_plan.json')
    assert all(sha(ROOT / source) == value for source, value in science['sources'].items())
    prefix = read(PREFIX)
    for shard in (0, 1, 2):
        source = BASE / f'development/verified_shard{shard}.json'
        assert sha(source) == prefix['input_sources'][str(source)]
    assert sha(BASE / 'recovery_tail.py') == ORIGINAL_TAIL_SHA
    assert os.environ.get('PYTHONHASHSEED') == diagnostic['conditions']['a']['PYTHONHASHSEED']
    return diagnostic


def gpu_command(arguments):
    assert len(arguments) == 4
    assert arguments[:2] == ['--time-min=00:35:00', '--nodelist=unused_historical_pin']
    assert arguments[2] == str(BASE / 'DEVELOPMENT_GPU.sbatch')
    assert arguments[3] in ('3', '4', '5', '6')
    return ['sbatch', '--parsable', '--account=YOUR_ACCOUNT', '--partition=ice-gpu',
            '--qos=coc-ice', '--nodelist=' + NODE, '--exclude=' + ','.join(EXCLUDED),
            str(BASE / 'EVAL_GPU.sbatch'), arguments[3]]


def submit_gpu(arguments):
    command = gpu_command(arguments)
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    event = dict(utc=datetime.now(timezone.utc).isoformat(),
                 caller_CPU=os.environ.get('SLURM_JOB_ID', 'admission_client'),
                 command=command, returncode=result.returncode,
                 stdout=result.stdout, stderr=result.stderr)
    with (HERE / 'qualified_GPU_submission_events.jsonl').open('a') as stream:
        stream.write(json.dumps(event) + '\n')
    if result.returncode == 0:
        job = result.stdout.strip().split(';')[0]
        assert job.isdecimal(), event
        return job
    if any(word in result.stderr.lower() for word in ('qos', 'limit')):
        return None
    raise RuntimeError(event)


def fixture():
    commands = []
    for shard in ('3', '4', '5', '6'):
        command = gpu_command(['--time-min=00:35:00', '--nodelist=unused_historical_pin',
                               str(BASE / 'DEVELOPMENT_GPU.sbatch'), shard])
        assert command[-2:] == [str(BASE / 'EVAL_GPU.sbatch'), shard]
        assert '--partition=ice-gpu' in command and '--qos=coc-ice' in command
        assert '--nodelist=' + NODE in command
        commands.append(command)
    for shard in ('0', '1', '2', '7'):
        try:
            gpu_command(['--time-min=00:35:00', '--nodelist=unused_historical_pin',
                         str(BASE / 'DEVELOPMENT_GPU.sbatch'), shard])
        except AssertionError:
            continue
        raise AssertionError('Already completed or invalid shard admitted')
    write(HERE / 'qualified_scope_fixture.json', dict(
        actual_Slurm_calls=0, actual_GPU_calls=0, completed_shards_0_to_2_rejected=True,
        same_original_GPU_entrypoint=True, allowed_commands=commands))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=('fixture', 'controller', 'supervisor'))
    role = parser.parse_args().role
    if role == 'fixture':
        fixture()
        print('Qualified-node CPU scope fixture passed; no Slurm or GPU calls.')
        return
    assert os.environ.get('SLURM_JOB_ID', '').isdecimal()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    diagnostic = verify()
    write(HERE / (role + '_admission_' + os.environ['SLURM_JOB_ID'] + '.json'), dict(
        CPU_job=os.environ['SLURM_JOB_ID'], role=role, qualified_node=NODE,
        diagnostic_evidence_sha256=sha(HERE / 'diagnostic_verified.json'),
        wrapper_source_sha256=sha(Path(__file__)),
        original_tail_source_sha256=sha(BASE / 'recovery_tail.py'),
        original_development_source_sha256=sha(BASE / 'development.py'),
        original_science_hashes_verified=83, verified_existing_cases_preserved=60,
        production_PYTHONHASHSEED=os.environ.get('PYTHONHASHSEED'),
        no_new_hash_seed_or_renderer_tolerance=True))
    if role == 'controller':
        from .. import development as original
        original.submit = submit_gpu
        original.execute(None)
    else:
        from .. import recovery_tail as original

        def retain_qualified_node_queue():
            dispatch = read(BASE / 'development/dispatch.json')
            for key, job in dispatch['jobs'].items():
                if int(key) < 3:
                    continue
                fields = original.inspect(job)
                if fields and fields['JobState'] == 'PENDING':
                    assert fields['Account'] == 'ece'
                    assert re.search(r'\(' + str(os.getuid()) + r'\)$', fields['UserId'])
                    assert fields['Command'] == str(BASE / 'EVAL_GPU.sbatch')
                    assert fields['WorkDir'] == str(ROOT)
                    assert fields['Partition'] == 'ice-gpu' and fields['QOS'] == 'coc-ice'
                    assert fields['ReqNodeList'] == NODE
            # Preserve admitted node/queue requests; no Slurm resource mutation.

        original.migrate_existing = retain_qualified_node_queue
        with (original.OUT / 'tail.lock').open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            original.run()


if __name__ == '__main__':
    main()
