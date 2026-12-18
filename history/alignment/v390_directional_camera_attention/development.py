"""Run the clean-selected attention adjustment through the locked v184 evaluator."""

from argparse import ArgumentParser
from contextlib import contextmanager
from unittest.mock import patch

from v33.common import digest, sha, write
from v365_camera_isolation import development as original
from . import screen


OUT = screen.BASE / 'development'
REGISTRY = OUT / 'registry.json'
FREEZE = original.freeze
read = screen.read


def freeze(job):
    FREEZE(job)
    registry = read(REGISTRY)
    plan, result = screen.checked(), screen.read(screen.BASE / 'verified.json')
    registry['candidate_clean_minimum'] = plan['required_clean_successes']
    for entry in registry['arms'].values():
        file = entry['path']
        evaluation = read(file)
        recipe = evaluation['recipe']
        assert recipe['fraction'] == result['selected'][recipe['arm']]
        recipe.update(blocks=list(plan['blocks']), attention_route=plan['camera_route'])
        evaluation['recipe_sha256'] = digest(recipe)
        evaluation['sources'].update({str(f): sha(f) for f in (screen.BASE / 'attention.py', screen.BASE / 'development.py')})
        evaluation['identity_sha256'] = digest({k: v for k, v in evaluation.items() if k != 'identity_sha256'})
        entry['identity_sha256'] = evaluation['identity_sha256']
        write(file, evaluation)
    registry['identity_sha256'] = digest({k: v for k, v in registry.items() if k != 'identity_sha256'})
    write(REGISTRY, registry)


@contextmanager
def branch():
    with patch.multiple(original, BASE=screen.BASE, OUT=OUT, REGISTRY=REGISTRY, freeze=freeze, screen=screen):
        yield


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('dispatch', 'score'))
    cli.add_argument('first')
    cli.add_argument('second', nargs='?', type=int)
    args = cli.parse_args()
    with branch():
        if args.stage == 'dispatch':
            original.dispatch(args.first)
        else:
            original.score(args.first, args.second)
