"""Verify and archive the fitted heads and independent clean readout evidence."""

from argparse import ArgumentParser
from collections import defaultdict
from statistics import mean

from research_week_20261204.grasp_handoff.archive import publish
from .early_visual import ARMS, HERE, LEADS, PLAN, TRAIN, VALIDATION, read, sha, write


def archive(job):
    out = HERE/f'early_visual_GPU_{job}'
    result = out/'verified.json'
    frames, heads = out/'frames.json', out/'heads.json'
    receipt = read(result)
    assert receipt['plan'] == sha(PLAN) and receipt['validation_labels'] == sha(VALIDATION)
    assert receipt['plus_training_inputs'] == receipt['new_policy_rollouts'] == 0
    assert sha(frames) == receipt['frames'] and sha(heads) == receipt['heads']
    frame_hashes = read(frames)
    train_episodes, val_episodes = ({int(k.split('/')[0]) for k in frame_hashes[s]}
                                    for s in ('train','validation'))
    assert train_episodes.isdisjoint(val_episodes)
    assert all(k in frame_hashes['validation'] for k in (f"{r['episode']}/{r['frame']}" for r in receipt['rows']))
    assert len(receipt['rows']) == len({(r['episode'], r['frame'], r['lead'], tuple(r['role'])) for r in receipt['rows']})
    for lead in LEADS:
        group = defaultdict(list)
        for r in receipt['rows']:
            if r['lead'] == lead:
                group[r['episode']].append(r)
        summary = receipt['by_lead'][str(lead)]
        assert summary['episodes'] == len(group) and summary['frames'] == sum(map(len, group.values()))
        for arm in ARMS:
            value = mean(mean(r['error_cm'][arm]['xy_cm'] for r in rows) for rows in group.values())
            assert abs(value-summary['mean'][arm]['xy_cm']) < 1e-9
    proof = out/'readback.json'
    write(proof, dict(result=sha(result), train_labels=sha(TRAIN), validation_labels=sha(VALIDATION),
                      episodes=dict(train=len(train_episodes), validation=len(val_episodes)), paired_error_verified=True,
                      coverage=receipt['by_lead'], passed=receipt['controls_qualification_supported']))
    publish(out, {str(p): sha(p) for p in (result, frames, heads, proof)},
            f'early_carry_clean_readout_{job}', 'shared_receipt.json', reserved_bytes=512_000_000)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('job', type=int)
    archive(cli.parse_args().job)
