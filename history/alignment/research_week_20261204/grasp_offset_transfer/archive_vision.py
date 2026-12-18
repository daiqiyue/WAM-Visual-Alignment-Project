"""Archive the fitted readout and its finite clean validation evidence."""
from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

HERE = Path(__file__).resolve().parent


def run(train, test):
    model = read(train / 'trained.json')
    results = read(test / 'verified.json')
    assert model['examples'] == results['train_examples'] == 272
    inputs = dict(model['sources'])
    inputs.update(results['snapshots'])
    for name, key in (('predictions.json', 'predictions'), ('cases.csv', 'cases')):
        p = test / name
        assert sha(p) == results[key]
        inputs[str(p)] = results[key]
    publish(HERE, inputs, 'grasp_offset_vision_dec05', 'vision_shared_receipt.json')


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
