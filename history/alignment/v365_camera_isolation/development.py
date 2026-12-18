"""Evaluate the clean-approved camera isolation rules in the fixed Plus protocol."""

from argparse import ArgumentParser
import os
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v166_clean_object_motion_readout.probe import slurm_done
from v363_shared_noise_flow import development as prior

from . import screen


BASE = screen.BASE
OUT = BASE / 'development'
REGISTRY = OUT / 'registry.json'
NODES = ('compute-node', 'compute-node', 'compute-node', 'compute-node')
endpoint = prior.endpoint
read = prior.read


def verified():
    p = screen.checked()
    result = read(BASE / 'verified.json')
    assert result['plan'] == p['identity_sha256'] and result['no_plus_inputs'] and result['no_model_updates']
    assert result['clean_windows'] == 142 and result['clean_episodes'] == 71
    assert sha(result['source']) == result['source_sha256']
    return result


def freeze(job):
    result = verified()
    assert result['job'] == job
    design = screen.checked()
    selected = result['selected']
    assert selected and all(a in screen.RUN_ARMS and v in screen.FRACTIONS for a, v in selected.items())
    manifest, protocol = endpoint.REFERENCE.checked()
    native = read(endpoint.ANCHOR)
    assert native['complete_protocol'] and native['checkpoints']['candidate'] == design['checkpoint']
    assert manifest['case_ids'] == [r['case_id'] for r in native['rows']]
    point = screen.gallery.checked()['source_checkpoint']
    assert point['receipt']['sha256'] == design['checkpoint']
    available, fs = endpoint.quota(), os.statvfs(BASE)
    assert min(available['hard_limit_bytes']-available['used_bytes'], fs.f_bavail*fs.f_frsize) >= len(selected)*endpoint.shared.hard.LOCAL_BYTES
    assert min(available['file_limit']-available['files'], fs.f_favail) >= 3000*len(selected)
    paths = (Path(__file__), BASE / 'DEVELOPMENT_CPU.sbatch', BASE / 'DEVELOPMENT_GPU.sbatch', screen.PLAN,
             BASE / 'verified.json', Path(result['source']), endpoint.ANCHOR, endpoint.REFERENCE.MANIFEST,
             endpoint.RENDERER.CONTRACT)
    registry = dict(utc=now(), arms={}, protocol=protocol['identity_sha256'], candidate_clean_minimum=0,
                    direct_policy=True, development_only=True)
    for arm, fraction in selected.items():
        recipe = dict(arm=arm, fraction=fraction, checkpoint=design['checkpoint'], clean_selection=sha(BASE / 'verified.json'))
        plan = dict(utc=now(), arm=arm, point=point, recipe=recipe, recipe_sha256=digest(recipe),
                    cases=manifest['case_ids'], protocol=registry['protocol'], replan_steps=8,
                    clean_fixture=manifest['fixtures']['clean_t00_i07'],
                    renderer=endpoint.RENDERER.checked(endpoint.RENDERER.CONTRACT)['identity_sha256'],
                    original_clean_only=True, shared_writes=0, plus_not_used_for_fit=True,
                    sources={str(f): sha(f) for f in paths})
        plan['identity_sha256'] = digest(plan)
        target = OUT / arm / 'plan.json'
        assert not target.exists()
        write(target, plan)
        registry['arms'][arm] = dict(path=str(target), identity_sha256=plan['identity_sha256'])
    registry['identity_sha256'] = digest(registry)
    write(REGISTRY, registry)


class Policy(prior.locked.Policy):
    def __init__(self, runtime, arm):
        super().__init__(runtime, arm)
        plan = read(OUT / arm / 'plan.json')
        self.recipe = dict(identity=plan['recipe_sha256'], **plan['recipe'])
        assert digest(plan['recipe']) == plan['recipe_sha256'] and plan['recipe']['arm'] == arm

    def action(self, current, seed):
        if self.calls == 0 and self.dest is not None and not getattr(self, 'ipc_preflight_active', False):
            target = self.dest / 'camera_recipe.json'
            assert not target.exists()
            write(target, self.recipe)
        mixed = screen.memory(self.runtime, current, seed, self.recipe['arm'], self.recipe['fraction'])
        with (patch.object(self.runtime, 'action_conditioning_pass', return_value=(None, None)),
              patch.object(self.runtime, 'memories', return_value=mixed)):
            return super().action(current, seed)


def summarize(registry):
    native = read(endpoint.ANCHOR)
    assert native['protocol'] == registry['protocol']
    reference = [dict(r, arm='v184', success=r['candidate']) for r in native['rows']]
    rows, hashes = {'v184': reference}, {str(endpoint.ANCHOR): sha(endpoint.ANCHOR)}
    for arm, entry in registry['arms'].items():
        plan = read(entry['path'])
        candidates = []
        for shard in range(7):
            path = OUT / arm / f'verified_shard{shard}.json'
            accepted = read(path)
            slurm_done(accepted['job'])
            assert accepted['eval_plan_sha256'] == plan['identity_sha256']
            for row in accepted['rows']:
                recipe = read(Path(row['metadata']).with_name('camera_recipe.json'))
                assert recipe == dict(identity=plan['recipe_sha256'], **plan['recipe'])
                candidates.append(dict(row, camera_recipe_sha256=recipe['identity']))
            hashes[str(path)] = sha(path)
        assert len(candidates) == 140 and [r['case_id'] for r in candidates] == plan['cases']
        assert all(r[k] == a[k] for r, a in zip(candidates, reference, strict=True) for k in endpoint.IDENTITY)
        rows[arm] = candidates
    metrics = {}
    for name, n in endpoint.BY_CATEGORY.items():
        group = {a: [r for r in src if r['category'] == name or (name == 'OOD' and r['suite'] == 'plus')]
                 for a, src in rows.items()}
        assert all(len(v) == n for v in group.values())
        contrasts = {}
        for arm in registry['arms']:
            population = group['v184'] + group[arm]
            contrasts[arm] = dict(**paired(population, 'v184', arm), task_95pp=cluster_interval(population, 'v184', arm))
        metrics[name] = dict(cases=n, successes={a: sum(r['success'] for r in v) for a, v in group.items()},
                             contrasts=contrasts)
    target = OUT / 'paired.json'
    assert not target.exists()
    write(target, dict(utc=now(), registry=registry['identity_sha256'], direct_development_only=True,
                       metrics=metrics, rows=rows, sources=hashes))
    print(metrics, flush=True)


def dispatch(job):
    result = verified() if (BASE / 'verified.json').exists() else screen.audit(job)
    if not result['selected']:
        target = OUT / 'not_run.json'
        assert not target.exists()
        write(target, dict(utc=now(), clean_selection=sha(BASE / 'verified.json'),
                           reason='No deployment candidate preserved the prespecified held-clean accuracy'))
        return
    with patch.multiple(prior, BASE=BASE, OUT=OUT, REGISTRY=REGISTRY, ARMS=tuple(result['selected']),
                        NODES=NODES, freeze=freeze, summarize=summarize):
        prior.dispatch(job)


def score(arm, shard):
    registry = read(REGISTRY)
    assert arm in registry['arms'] and 0 <= shard <= 6
    with patch.multiple(prior, BASE=BASE, OUT=OUT, ARMS=tuple(registry['arms']), Policy=Policy):
        prior.score(arm, shard)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='stage', required=True)
    modes.add_parser('dispatch').add_argument('job')
    gpu = modes.add_parser('score')
    gpu.add_argument('arm')
    gpu.add_argument('shard', type=int)
    args = parser.parse_args()
    if args.stage == 'dispatch':
        dispatch(args.job)
    else:
        score(args.arm, args.shard)
