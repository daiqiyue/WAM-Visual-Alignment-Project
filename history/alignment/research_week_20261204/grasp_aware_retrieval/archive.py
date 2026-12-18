"""Publish the calibrated posterior and scored paired tables under the team cap."""
import json
from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import sha

HERE = Path(__file__).resolve().parent


def archive(clean, covariance, risk, relation):
    result = json.loads((covariance/'verified.json').read_text())
    assert result['train_episodes']==308 and result['validation_episodes']==70
    files = dict(result['assets'])
    for directory, key in ((clean, 'episodes'), (risk, 'clean_episodes'), (relation, 'n')):
        proof = directory/'verified.json'
        assert json.loads(proof.read_text())[key]==70
        for p in (proof,directory/'paired_cases.csv'):
            files[str(p)] = sha(p)
    publish(HERE, files, 'grasp_aware_retrieval_dec05', 'shared_receipt.json')


if __name__=='__main__':
    archive(*(Path(p) for p in sys.argv[1:]))
