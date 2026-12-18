"""Export one verified clean replica endpoint into the course storage area."""

from argparse import ArgumentParser
from pathlib import Path

from research_week_20261204.grasp_handoff.archive import publish
from v33.common import sha, write
from .replica_coverage import json_coverage
from .replica_training import END, HERE, OUTPUT, PLAN, SEEDS, checked, full_coverage, original


def archive(seed):
    _, _, plan, rows = checked(seed)
    seed_dir = OUTPUT / f'order_{seed}'
    summary, = seed_dir.glob('*/completed.json')
    result = original.read(summary)
    assert result['seed'] == seed and result['plan'] == plan['identity_sha256'] and result['clean_only']
    assert result['coverage'] == json_coverage(full_coverage(rows)) and result['new_rollouts'] == 0
    point = result['point']
    assert point['step'] == END and point['exact_parameter_optimizer_rng_roundtrip'] and point['physical_action_roundtrip']
    checkpoint = summary.with_name(f'checkpoint_{END:05}.pt.gz')
    validation = summary.with_name(f'validation_{END}.json')
    assert str(checkpoint) == point['receipt']['path'] and sha(checkpoint) == point['receipt']['sha256']
    assert str(validation) == point['validation'] and sha(validation) == point['validation_sha256']
    trace = summary.with_name('updates.jsonl')
    assert sha(trace) == result['update_log']
    prefix = []
    if (summary.parent / 'resume.json').exists():
        resume = original.read(summary.parent / 'resume.json')
        prefix = [resume['verified_prior_update_prefix']]
        files = [summary.parent / 'resume.json']
    else:
        files = [summary.parent / 'qualification.json']
    plan_copy = seed_dir / 'frozen_plan.json'
    if not plan_copy.exists():
        write(plan_copy, plan)
    assert sha(plan_copy) == sha(PLAN)
    files.extend((plan_copy, checkpoint, validation, trace, summary))
    files.extend(Path(p) for p in prefix)
    receipt = f'replica_{seed}_shared_receipt.json'
    publish(HERE, {str(path): sha(path) for path in files}, f'appearance_router_replica_{seed}',
            receipt, reserved_bytes=512_000_000)
    export = original.read(HERE / receipt)
    public_path = Path(export['root']) / checkpoint.relative_to(HERE)
    assert checkpoint.samefile(public_path) and sha(public_path) == point['receipt']['sha256']
    write(seed_dir / 'exported_endpoint.json', dict(seed=seed, plan=plan['identity_sha256'],
          point=dict(point, receipt=dict(point['receipt'], path=str(public_path))), training=sha(summary)))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int, choices=SEEDS)
    archive(parser.parse_args().seed)
