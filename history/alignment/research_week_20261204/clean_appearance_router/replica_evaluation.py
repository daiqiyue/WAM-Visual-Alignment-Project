"""Evaluate each verified replica on the same fixed official comparison."""

from argparse import ArgumentParser
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

from research_week_20261204.local_grasp_likelihood import run as localizer
from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from v33.common import write
from . import certified_replica_renderer, expanded_panel, expanded_panel_report
from .fresh_panel_plan import HERE
from .replica_coverage import json_coverage
from .replica_training import END, OUTPUT, PLAN as TRAINING, SEEDS, checked, full_coverage


LOCK = HERE / 'replica_evaluation_lock.json'
RUNS = HERE / 'replica_evaluation'


def execution(seed):
    declared = panel.read(LOCK)
    assert declared['variants'] == list(SEEDS) and declared['planned_rollouts'] == 840
    assert all(panel.sha(Path(path)) == digest for path, digest in declared['sources'].items())
    manifest, policy, cases, witnesses = expanded_panel.locked_inputs()
    primary, shards = expanded_panel.checked_execution(cases)
    assert list(cases) == declared['fixed_case_ids'] and list(expanded_panel.ARMS) == declared['roles']
    _, _, train_plan, rows = checked(seed)
    seed_training = OUTPUT / f'order_{seed}'
    report, = seed_training.glob('*/completed.json')
    exported = panel.read(seed_training / 'exported_endpoint.json')
    source = panel.read(report)
    assert (seed, train_plan['identity_sha256'], panel.sha(report)) == (exported['seed'], exported['plan'], exported['training'])
    assert source['seed'] == seed and source['clean_only'] and source['new_rollouts'] == 0
    assert source['coverage'] == json_coverage(full_coverage(rows))
    point = exported['point']
    assert point['step'] == END and point['receipt']['path'].startswith('/path/to/shared/')
    assert point['exact_parameter_optimizer_rng_roundtrip'] and point['physical_action_roundtrip']
    assert panel.sha(Path(point['receipt']['path'])) == point['receipt']['sha256'] == source['point']['receipt']['sha256']
    assert point['checkpoint_fingerprint'] == source['point']['checkpoint_fingerprint']
    target = RUNS / f'order_{seed}'
    target.mkdir(parents=True, exist_ok=True)
    binding = target / 'execution.json'
    stored = panel.read(binding) if binding.exists() else None
    release = certified_replica_renderer.CERTIFICATE
    if stored is not None:
        renderer = stored.get('renderer')
    elif release.exists():
        renderer = dict(certificate=str(release), digest=panel.sha(release))
    else:
        renderer = None
    if renderer is not None:
        certified_replica_renderer.load(Path(renderer['certificate']), renderer['digest'])
    record = dict(science=panel.sha(LOCK), primary=primary, seed=seed, checkpoint=point['receipt']['sha256'],
                  checkpoint_export=panel.sha(seed_training / 'exported_endpoint.json'), training=panel.sha(report),
                  order=shards, renderer=renderer, source=panel.sha(Path(__file__)))
    if not binding.exists():
        write(binding, record)
    assert panel.read(binding) == record
    return target, binding, (manifest, dict(policy, checkpoint=record['checkpoint']), cases, witnesses), point


@contextmanager
def bound_replica(seed):
    target, binding, inputs, point = execution(seed)
    record = panel.read(binding)
    base_extractor = expanded_panel.old.Extractor
    renderer = record.get('renderer')
    worker = expanded_panel.render_worker if renderer is None else partial(certified_replica_renderer.worker, **renderer)

    class ReplicaExtractor(base_extractor):
        def __init__(self, directory):
            replacement = dict(point=dict(point, fingerprint=point['checkpoint_fingerprint']), checkpoint_plan=str(TRAINING))
            with patch.object(localizer.probe, 'checked', return_value=replacement):
                super().__init__(directory)

    with patch.multiple(expanded_panel, HERE=target, EXECUTION=binding,
                        render_worker=worker,
                        locked_inputs=lambda: inputs,
                        checked_execution=lambda cases: (panel.sha(binding), record['order'])), \
            patch.multiple(expanded_panel_report, HERE=target, EXECUTION=binding,
                           OUT=target / 'expanded_results', locked_inputs=expanded_panel.locked_inputs,
                           checked_execution=expanded_panel.checked_execution), \
            patch.object(expanded_panel.old, 'Extractor', ReplicaExtractor):
        yield


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'run', 'report', 'final'))
    parser.add_argument('seed', type=int, choices=SEEDS)
    parser.add_argument('slot', type=int, choices=range(expanded_panel.SHARDS), nargs='?')
    args = parser.parse_args()
    if args.command == 'check':
        target, binding, _, _ = execution(args.seed)
        print(target, panel.sha(binding), flush=True)
    else:
        with bound_replica(args.seed):
            if args.command == 'run':
                assert args.slot is not None
                expanded_panel.run(args.slot)
            else:
                expanded_panel_report.main(args.command == 'final')
