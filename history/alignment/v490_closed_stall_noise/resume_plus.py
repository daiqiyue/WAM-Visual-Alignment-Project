"""Continue Plus dispatch with the verified clean receipt and existing job journal."""

from argparse import ArgumentParser
from hashlib import sha256
import fcntl
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent
NODES = ('compute-node','compute-node','compute-node')
ICE_NODES = ('compute-node','compute-node','compute-node')


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def submit(*commands):
    result = subprocess.run(['sbatch', '--parsable', *commands], capture_output=True, text=True)
    if 'QOSMaxSubmitJobPerUserLimit' in result.stderr:
        print('SUBMISSION_LIMIT_FULL', flush=True)
        return None
    if result.returncode:
        raise RuntimeError(result.stderr)
    job = result.stdout.strip()
    assert job.isdigit(), job
    return job


def main(alternate):
    clean = read(ROOT/'verified_clean.json')
    plan = read(ROOT/'plan.json')
    assert clean['plan'] == plan['identity_sha256'] and clean['success'] == len(clean['rows']) == 20
    assert [row['case'] for row in clean['rows']] == plan['cases'][:20]
    assert all(row['success'] for row in clean['rows'])
    for source in (clean['sources'], plan['sources']):
        assert all(sha(path) == value for path, value in source.items())
    manifest = ROOT/'plus_jobs.json'
    with (ROOT/'plus_submission.tsv').open('a+') as journal:
        fcntl.flock(journal, fcntl.LOCK_EX)
        if manifest.is_file():
            print(manifest.read_text(), end='')
            return
        journal.seek(0)
        submitted = dict(line.split() for line in journal if line.strip())
        assert set(submitted) <= set('123456') and len(set(submitted.values())) == len(submitted)
        for shard in range(1,7):
            key = str(shard)
            if key not in submitted:
                node = NODES[(shard-1)%len(NODES)]
                job = submit(f'--nodelist={node}', str(ROOT/'GPU.sbatch'), key)
                queue = 'coe-gpu'
                if job is None and alternate:
                    node = ICE_NODES[(shard-1)%len(ICE_NODES)]
                    job = submit('--partition=ice-gpu', '--qos=coc-ice', f'--nodelist={node}', str(ROOT/'GPU.sbatch'), key)
                    queue = 'ice-gpu'
                if job is None:
                    return
                journal.write(f'{key}\t{job}\n')
                journal.flush()
                print('ACCEPTED', key, job, queue, node, flush=True)
                submitted[key] = job
        jobs = [submitted[str(i)] for i in range(1,7)]
        controller = subprocess.check_output(['squeue','-h','-u','researcher','-o','%i'],text=True).splitlines()
        live = [job for job in jobs if job in controller]
        ended = set(jobs)-set(live)
        if ended:
            rows = subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(sorted(ended)),
                                            '-o','JobIDRaw,State,ExitCode'],text=True).splitlines()
            assert {row.split('|')[0] for row in rows if row.endswith('|COMPLETED|0:0')} == ended, rows
        depend = ['--dependency=afterok:'+':'.join(live)] if live else []
        job = submit(*depend, str(ROOT/'CPU.sbatch'), 'evaluate', 'audit', *jobs)
        if job is None and alternate:
            job = submit('--qos=coc-ice', *depend, str(ROOT/'CPU.sbatch'), 'evaluate', 'audit', *jobs)
        if job is not None:
            with manifest.open('x') as stream:
                json.dump(dict(gpu=jobs,audit=job),stream,indent=2)
                stream.write('\n')
            print('AUDIT_ACCEPTED',job,flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--alternate-ice', action='store_true')
    main(cli.parse_args().alternate_ice)
