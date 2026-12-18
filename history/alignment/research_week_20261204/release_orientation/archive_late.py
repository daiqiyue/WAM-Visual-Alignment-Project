"""Verify and preserve the clean pre-release readout assets."""

from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

HERE = Path(__file__).resolve().parent
W = HERE.parent


def main(job):
    fit = HERE / f'late_visual_{job}'
    replay = W / f'placement_settle/readout_{job}'
    receipt = fit / 'verified.json'
    proof = read(receipt)
    assert proof['train_samples'] == 799 and proof['train_episodes'] == 217
    assert proof['plus_inputs'] == proof['new_policy_rollouts'] == 0
    assert len(proof['held_events']) == 10
    assert sha(replay / 'predictions.json') == read(replay / 'verified.json')['predictions_sha256']
    files = {str(p): sha(p) for p in (receipt, replay / 'predictions.json')}
    for p in (fit / 'models.json', fit / 'clean_frame_hashes.json', replay / 'verified.json'):
        files[str(p)] = proof['evidence'][str(p)]
        assert sha(p) == files[str(p)]
    publish(W, files, 'carry_and_placement_dec05', f'late_visual_{job}_shared_receipt.json')


if __name__ == '__main__':
    main(int(sys.argv[1]))
