"""Export a wrist readout in the existing external-then-wrist controller format."""

from argparse import ArgumentParser
from pathlib import Path

from ..qualify import read, sha, write
from .qualify import LOCK


def for_retrieval(rows):
    result = []
    for row in rows:
        geometry = {key: row[key] for key in ('name', 'fixed', 'mean')}
        if not row['fixed']:
            wrist = row['wrist']
            assert len(wrist['scale']) == len(wrist['weights']) == 32
            geometry.update(points=row['points'], prior=row['prior'],
                            dino=dict(scale=[1.] * 32 + wrist['scale'], weights=[0.] * 32 + wrist['weights']))
        result.append(geometry)
    return result


def export(qualification):
    proof, model = qualification / 'verified.json', qualification / 'models.json'
    manifest = read(proof)
    assert manifest['lock'] == sha(LOCK) and manifest['clean_screen_passed'] and manifest['plus_inputs'] == 0
    assert manifest['sources'][str(model)] == sha(model)
    adapted = {task: for_retrieval(rows) for task, rows in read(model).items()}
    assert set(adapted) == {str(task) for task in range(10)}
    write(qualification / 'wrist_retrieval_readout.json', dict(fit=sha(proof), models=adapted))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('qualification', type=Path)
    export(parser.parse_args().qualification.resolve())
