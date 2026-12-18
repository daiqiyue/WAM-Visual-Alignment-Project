"""Preserve the complete clean feedback comparison and its verified trajectories."""

from argparse import ArgumentParser
from pathlib import Path

from research_week_20261204.grasp_handoff.archive import publish

from .run import digest, locked, read


def archive(finished):
    plan = locked()
    complete = finished / 'verified.json'
    result = read(complete)
    assert result['trajectories'] == 140 and len(result['trials']) == 70
    assert result['plus_training_inputs'] == 0
    files = {str(complete): digest(complete)}
    assert len(result['sources']) == len(plan['episodes'])
    for task, episodes in plan['episodes'].items():
        receipt = finished / f'task_{task}' / 'verified.json'
        trace = receipt.with_name('actions_and_tracking.npz')
        checked = read(receipt)
        assert checked['smoke'] is False and [r['episode'] for r in checked['trials']] == episodes
        assert result['sources'][str(receipt)] == digest(receipt)
        assert checked['arrays'] == digest(trace)
        files.update({str(receipt): result['sources'][str(receipt)], str(trace): checked['arrays']})
    smoke = finished / 'smoke' / 'task_0' / 'verified.json'
    arrays = smoke.with_name('actions_and_tracking.npz')
    trial = read(smoke)
    assert trial['smoke'] is True and len(trial['trials']) == 1
    assert trial['arrays'] == digest(arrays)
    files.update({str(smoke): digest(smoke), str(arrays): trial['arrays']})
    publish(finished, files, 'clean_feedback_dec06', 'shared_receipt.json', reserved_bytes=512_000_000)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('finished', type=Path)
    args = parser.parse_args()
    archive(args.finished.absolute())
