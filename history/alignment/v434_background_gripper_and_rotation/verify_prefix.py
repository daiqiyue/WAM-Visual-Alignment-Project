"""Check complete diagnostic shards while other locked cases are still running."""

from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from v33.common import sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from . import probe


ROOT = probe.ROOT
REPLAY = probe.prior.replay


def verify_case(row, record, prior):
    name = row['condition']
    _, switch, columns = next(c for c in probe.CONDITIONS if c[0] == name)
    assert row['privileged'] and row['branch_step'] == switch
    assert row['prefix_hash'] == prior['past_actions_sha256']
    assert row['starting_rgb'] == prior['raw_and_reference_rgb'] and row['branch_physics'] == prior['branch_physics_sha256']
    assert row['seeds'] == [REPLAY.BASE_SEED + step // REPLAY.BLOCK
                           for step in range(switch, row['final_step'], REPLAY.BLOCK)]
    for path, expected in ((record['actions'], record['actions_sha256']), (prior['actions'], prior['actions_sha256']),
                           (row['actions'], row['actions_sha256']), (row['witness'], row['witness_sha256'])):
        assert sha(path) == expected
    initial_commands = np.load(record['actions'], allow_pickle=False)
    full_commands = np.load(prior['actions'], allow_pickle=False)
    issued = np.load(row['actions'], allow_pickle=False)
    with np.load(row['witness'], allow_pickle=False) as packet:
        raw, clean = packet['native'], packet['clean']
    assert raw.shape == clean.shape == (len(row['seeds']), REPLAY.BLOCK, 7)
    np.testing.assert_array_equal(raw[0], initial_commands[switch:switch + REPLAY.BLOCK])
    np.testing.assert_array_equal(clean[0], full_commands[:REPLAY.BLOCK])
    recombined = np.concatenate([probe.prior.mix(a, b, columns) for a, b in zip(raw, clean, strict=True)])
    np.testing.assert_array_equal(issued, recombined[:len(issued)])
    assert issued.shape == (row['final_step'] - switch, 7)
    return len(issued) // REPLAY.BLOCK


def summarize(shards):
    plan = probe.prior.read(probe.PLAN)
    old = probe.prior.read(probe.ARCHIVED)['pairs']
    full = probe.prior.history()
    with (ROOT / 'submission.tsv').open(newline='') as source:
        jobs = {int(row['shard']): row['job'] for row in csv.DictReader(source, delimiter='\t')}
    cases, receipts = {}, {}
    blocks = 0
    for shard in shards:
        job = jobs[shard]
        slurm_done(job)
        source = ROOT / f'GPU_{job}/completed.json'
        receipt = probe.prior.read(source)
        receipts[str(source)] = sha(source)
        assert receipt['plan'] == plan['identity_sha256'] and receipt['shard'] == shard
        assert receipt['no_new_model_updates'] and receipt['release_checkpoint'] == plan['source_checkpoint']['receipt']['sha256']
        assert [(r['case'], r['condition']) for r in receipt['rows']] == [
            (case, arm) for case in plan['shards'][str(shard)] for arm, _, _ in probe.CONDITIONS]
        for row in receipt['rows']:
            case = row['case']
            blocks += verify_case(row, plan['cases'][case], full[case])
            cases.setdefault(case, dict(old[case]))[row['condition']] = row['success']
    assert len(cases) == sum(len(plan['shards'][str(shard)]) for shard in shards)
    counts = {name: sum(row[name] for row in cases.values()) for name in next(iter(cases.values()))}
    target = ROOT / f'partial_verified_{len(cases):03}.json'
    assert not target.exists()
    write(target, dict(scope='Completed fixed diagnostic subset only', shards=shards, counts=counts,
                       pairs=cases, full_action_blocks_verified=blocks, new_direct_scores=0,
                       receipts=receipts, plan_sha256=sha(probe.PLAN)))
    print('PRIVILEGED_SUBSET_VERIFIED', len(cases), counts, 'action_blocks', blocks, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('shards', nargs='+', type=int, choices=range(REPLAY.SHARDS))
    args = parser.parse_args()
    assert len(args.shards) == len(set(args.shards))
    summarize(args.shards)
