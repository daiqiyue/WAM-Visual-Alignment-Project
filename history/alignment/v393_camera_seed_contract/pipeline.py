"""Deploy the locked attention recipes with the native per-chunk video seed contract."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v365_camera_isolation import development as evaluator
from v390_directional_camera_attention import screen as directional
from v391_static_key_attention import screen as static
from v392_geometry_video_links import screen as geometry
from .policy import Policy


BASE = Path(__file__).resolve().parent
METHODS = {m.ARM: m for m in (directional, static, geometry)}
ORIGINAL_FREEZE = evaluator.freeze
read = directional.read


def paths(arm):
    root = BASE / arm
    return root, root / 'development'


@contextmanager
def configured(arm, qualification=None):
    method = METHODS[arm]
    root, out = paths(arm)
    registry_path = out / 'registry.json'
    view = SimpleNamespace(BASE=root, PLAN=method.PLAN, checked=method.checked, gallery=method.gallery,
                           memory=method.memory, FRACTIONS=method.FRACTIONS, RUN_ARMS=method.RUN_ARMS)

    def freeze(job):
        assert qualification is not None
        ORIGINAL_FREEZE(job)
        registry = read(registry_path)
        design = method.checked()
        registry['candidate_clean_minimum'] = design['required_clean_successes']
        assert set(registry['arms']) == {arm}
        entry = registry['arms'][arm]
        dest = Path(entry['path'])
        deployed = read(dest)
        recipe = deployed['recipe']
        recipe.update(blocks=design['blocks'], attention_route=design['camera_route'],
                      video_seed_rule='same native base seed plus actual chunk index verified at prepare_current',
                      qualification=sha(qualification))
        deployed['recipe_sha256'] = digest(recipe)
        files = (Path(__file__), BASE / 'policy.py', BASE / 'qualification.py', qualification,
                 method.BASE / 'verified.json')
        deployed['sources'].update({str(f): sha(f) for f in files})
        deployed['identity_sha256'] = digest({k: v for k, v in deployed.items() if k != 'identity_sha256'})
        entry['identity_sha256'] = deployed['identity_sha256']
        write(dest, deployed)
        registry['identity_sha256'] = digest({k: v for k, v in registry.items() if k != 'identity_sha256'})
        write(registry_path, registry)

    with patch.multiple(evaluator, BASE=root, OUT=out, REGISTRY=registry_path, screen=view, freeze=freeze, Policy=Policy):
        yield


def dispatch(arm, job, gate_job):
    slurm_done(gate_job)
    gate_file = BASE / f'GPU_{gate_job}/seed_verified.json'
    gate = read(gate_file)
    assert gate['checkpoint'] == METHODS[arm].checked()['checkpoint'] and gate['passed']
    assert gate['source_policy_sha256'] == sha(BASE / 'policy.py') and gate['two_virtual_trials'] == 2
    assert gate['evaluator_patch_verified'] and gate['ipc']['bitwise_equal_physical_actions']
    root, _ = paths(arm)
    source = METHODS[arm].BASE / 'verified.json'
    actual = read(source)
    assert actual['job'] == job
    dest = root / 'verified.json'
    if not dest.exists():
        with dest.open('xb') as stream:
            stream.write(source.read_bytes())
    assert sha(dest) == sha(source)
    with configured(arm, gate_file):
        evaluator.dispatch(job)


def score(arm, shard):
    with configured(arm):
        evaluator.score(arm, int(shard))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest='stage', required=True)
    for name, extras in (('dispatch', ('frozen_job', 'qualification_job')), ('score', ('shard',))):
        p = subs.add_parser(name)
        p.add_argument('arm', choices=tuple(METHODS))
        for key in extras:
            p.add_argument(key)
    args = vars(cli.parse_args())
    run = {'dispatch': dispatch, 'score': score}[args.pop('stage')]
    run(*args.values())
