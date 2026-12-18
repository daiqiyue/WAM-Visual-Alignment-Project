"""Verify the official confirmation camera path without loading a policy."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import traceback

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from .verify_reservation import HERE, RECEIPT, SOURCE


LOCK = HERE / 'post_route_rgb_execution_retry.json'
HEADLESS = HERE / 'headless_CPU_7593883/verified.json'
FIRST_RESULT = HERE / 'rgb_GPU_7594807/progress.json'


def freeze():
    assert not LOCK.exists()
    proof = read(HEADLESS)
    assert proof['passed'] and len(proof['checks']) == 160 and proof['scored_rollouts'] == 0
    panel = read(SOURCE)
    groups = defaultdict(list)
    for row in panel['cases']:
        groups[row['category']].append(row)
    assert len(groups) == 8 and all(len(group) == 20 for group in groups.values())
    selected = [row['case_id'] for group in sorted(groups) for row in sorted(
        groups[group], key=lambda r:(r['task_index'],r['init_state_id'],r['case_id']))[::10]]
    environment = HERE.parents[1] / 'expanded_plus/environment.py'
    failed = HERE / 'rgb_failed_7594807/post_route_rgb_execution.json'
    previous = read(FIRST_RESULT)
    assert previous['lock'] == sha(failed) and previous['scored_rollouts'] == 0
    assert [row['case'] for row in previous['rows']] == selected[:1] and previous['rows'][0]['passed']
    sources = (Path(__file__), HERE/'RGB.sbatch', HEADLESS, SOURCE, RECEIPT, environment, FIRST_RESULT, failed)
    write(LOCK, dict(sources={str(p):sha(p) for p in sources}, selected=selected, rendered_resets=2,
                     scored_rollouts=0, selection='Sorted by task, initial state, and case identifier, then use indexes 0 and 10 per category.'))
    print('Frozen 16 RGB checks, zero policy scores', sha(LOCK), flush=True)


def run():
    import torch
    from expanded_plus.environment import bind_renderer, initialized, signature
    from v33.common import allocation

    contract = read(LOCK)
    assert all(sha(Path(p)) == digest for p,digest in contract['sources'].items())
    slurm = allocation()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    index = {r['case_id']:r for r in read(SOURCE)['cases']}
    headless = {r['case']:r for r in read(HEADLESS)['checks']}
    out = HERE/f"rgb_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    binding, factory = bind_renderer(out/'renderer')
    rows = read(FIRST_RESULT)['rows']
    reused, = rows
    first, second = reused['signatures']
    assert first == second and first['post_warmup_simulator_state_sha256'] == headless[reused['case']]['physics']
    assert reused['case'] == contract['selected'][0] and not first['goal_before_policy']
    cases = out/'cases'
    cases.mkdir()
    for cid in contract['selected']:
        if cid == reused['case']:
            continue
        case = index[cid]
        signatures = []
        row = dict(case=cid, category=case['category'])
        try:
            for _ in range(contract['rendered_resets']):
                with initialized(factory,case,10) as (env,obs):
                    signatures.append(signature(env,obs,case))
            first, second = signatures
            matched = first['post_warmup_simulator_state_sha256'] == headless[cid]['physics']
            row.update(repeated_exact=first == second, matches_headless=matched,
                       reset_has_goal_before_policy=first['goal_before_policy'])
            # RGB digests validate replay without retaining the held-out images.
            assert first == second and matched and not first['goal_before_policy']
            row.update(passed=True, signatures=signatures)
        except Exception:
            row.update(passed=False, trace=traceback.format_exc(), signatures=signatures)
        rows.append(row)
        write(cases/f'{cid}.json', dict(lock=sha(LOCK), row=row, scored_rollouts=0))
        print(cid, case['category'], 'passed' if row['passed'] else 'infrastructure_issue', flush=True)
    passed = sum(r['passed'] for r in rows)
    write(out/'verified.json', dict(lock=sha(LOCK), job=os.environ['SLURM_JOB_ID'], allocation=slurm['NodeList'], reused=1,
                                    binding=binding, passed=passed, rows=rows, policy_actions=0,
                                    scored_rollouts=0, retained_images=0))
    assert passed == len(contract['selected'])


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze','run'))
    {'freeze':freeze,'run':run}[cli.parse_args().mode]()
