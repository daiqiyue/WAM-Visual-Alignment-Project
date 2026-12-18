"""Allow an existing pending rollout to run on any Plus-verified node."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


BASE = Path(__file__).resolve().parent
ALIGN = BASE.parent
PROOFS = {
    'compute-node': ('7235260', 'v338_dinov3_spatial_gradient_cap/development/current_spatial_edges/verified_shard3.json'),
    'compute-node': ('7234462', 'v333_dinov3_spatial_edges/development/current_spatial_edges/verified_shard2.json'),
    'compute-node': ('7235262', 'v338_dinov3_spatial_gradient_cap/development/current_spatial_edges/verified_shard5.json'),
    'compute-node': ('7230857', 'v305_stereo_distillation_development/development/stereo_distillation/verified_shard5.json'),
    'compute-node': ('7235263', 'v338_dinov3_spatial_gradient_cap/development/current_spatial_edges/verified_shard6.json'),
    'compute-node': ('7234465', 'v333_dinov3_spatial_edges/development/current_spatial_edges/verified_shard5.json'),
}


def query(*args):
    return subprocess.check_output(args, text=True).strip()


def fields(kind, key):
    return dict(token.split('=', 1) for token in query('scontrol', 'show', kind, '-o', key).split() if '=' in token)


def hosts(hostlist):
    return set(query('scontrol', 'show', 'hostnames', hostlist).splitlines()) if hostlist not in ('', '(null)') else set()


def read(path):
    return json.loads(path.read_text())


def qualification(protocol):
    jobs = ','.join(job for job, _ in PROOFS.values())
    accounting = {tuple(line.split('|')) for line in query('sacct', '-n', '-X', '-P', '-j', jobs,
                      '-o', 'JobIDRaw,State,ExitCode,NodeList').splitlines()}
    records = {}
    for node, (job, source) in PROOFS.items():
        path = ALIGN / source
        raw = path.read_bytes()
        data = json.loads(raw)
        assert (job, 'COMPLETED', '0:0', node) in accounting and str(data['job']) == job
        assert len(data['rows']) == len({r['case_id'] for r in data['rows']}) == 20
        assert all(r['suite'] == 'plus' and r['protocol_sha256'] == protocol for r in data['rows'])
        records[node] = dict(job=job, source=str(path), sha256=sha256(raw).hexdigest())
    return records


def locate():
    region = ALIGN / 'v351_region_array_recovery'
    directories = [BASE / 'development', *(region / arm / 'development' for arm in
                   ('target_neighborhood', 'displaced_neighborhood'))]
    jobs = {}
    for directory in directories:
        registry, dispatch = (read(directory / name) for name in ('registry.json', 'dispatch.json'))
        assert registry['identity_sha256'] == dispatch['registry']
        for arm, state in dispatch['arms'].items():
            for shard, job in state['jobs'].items():
                assert job not in jobs
                jobs[job] = directory, arm, shard, registry['protocol'], state.get('vetoed', {}).get(shard, [])
    return jobs


def update(args):
    ledger = locate()
    assert all(job in ledger for job in args.jobs)
    partition = fields('partition', 'coe-gpu')
    partition_nodes = hosts(partition['Nodes'])
    assert set(PROOFS) <= partition_nodes
    for job in args.jobs:
        directory, arm, shard, protocol, vetoes = ledger[job]
        before = fields('job', job)
        script = Path(before['Command'])
        assert before['UserId'].startswith(f"{os.environ['USER']}(") and before['Partition'] == 'coe-gpu'
        assert script.name == 'DEVELOPMENT_GPU.sbatch' and script.is_relative_to(directory.parent)
        assert before['NumNodes'] == '1' and 'gres/gpu:h100=1' in before['ReqTRES'].split(',')
        if before['JobState'] != 'PENDING':
            print(job, before['JobState'], 'unchanged')
            continue
        saves = directory / f'qualified_nodes_{job}.json'
        assert not saves.exists()
        proofs = qualification(protocol)
        allowed = set(proofs) - {record['node'] for record in vetoes}
        excluded = partition_nodes - allowed
        assert before['ReqNodeList'] in allowed and len(allowed) > 1
        command = ['scontrol', 'update', f'JobId={job}', 'ReqNodeList=', f'ExcNodeList={",".join(sorted(excluded))}']
        subprocess.run(command, check=True)
        after = fields('job', job)
        assert not hosts(after['ReqNodeList']) and hosts(after['ExcNodeList']) == excluded
        assert all(before[k] == after[k] for k in ('Command', 'SubmitLine', 'ReqTRES', 'TimeLimit', 'TimeMin', 'Features'))
        assert not hosts(after['NodeList']) or hosts(after['NodeList']) <= allowed
        receipt = dict(utc=datetime.now(timezone.utc).isoformat(), job=job, arm=arm, shard=shard, protocol=protocol,
                       original_required_node=before['ReqNodeList'], eligible_nodes=sorted(allowed),
                       excluded_nodes=sorted(excluded), new_state=after['JobState'], proofs=proofs)
        with saves.open('x') as handle:
            json.dump(receipt, handle, indent=2)
            handle.write('\n')
        print(job, after['JobState'], 'eligible nodes:', ' '.join(sorted(allowed)))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('jobs', nargs='+')
    update(parser.parse_args())
