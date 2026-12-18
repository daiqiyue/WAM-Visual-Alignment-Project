"""Directly evaluate the frozen clean static-background correction."""

from argparse import ArgumentParser
import json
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
ARM = 'static_background'
REGISTRY = OUT / 'registry.json'
endpoint = prior.endpoint
read = prior.read
NODES = ('compute-node', 'compute-node', 'compute-node',
         'compute-node', 'compute-node')


def freeze(job):
    fit, audit = screen.checked(), read(BASE / 'verified_action_screen.json')
    assert audit['job'] == job and audit['eligible_for_development']
    assert sha(audit['source']) == audit['source_sha256']
    manifest, protocol = endpoint.REFERENCE.checked()
    anchor = read(endpoint.ANCHOR)
    assert anchor['complete_protocol'] and anchor['checkpoints']['candidate'] == fit['checkpoint']
    assert manifest['case_ids'] == [r['case_id'] for r in anchor['rows']]
    point = screen.old.gallery.checked()['source_checkpoint']
    assert point['receipt']['sha256'] == fit['checkpoint']
    capacity = endpoint.quota()
    assert capacity['hard_limit_bytes'] - capacity['used_bytes'] >= endpoint.shared.hard.LOCAL_BYTES
    assert capacity['file_limit'] - capacity['files'] >= 3000
    paths = (Path(__file__), BASE / 'DEVELOPMENT_CPU.sbatch', BASE / 'DEVELOPMENT_GPU.sbatch', screen.PLAN,
             BASE / 'verified_action_screen.json', screen.ATLAS, endpoint.REFERENCE.MANIFEST, endpoint.RENDERER.CONTRACT)
    plan = dict(utc=now(), arm=ARM, point=point, cases=manifest['case_ids'], protocol=protocol['identity_sha256'],
                replan_steps=8, clean_fixture=manifest['fixtures']['clean_t00_i07'],
                renderer=endpoint.RENDERER.checked(endpoint.RENDERER.CONTRACT)['identity_sha256'],
                original_clean_only=True, plus_not_used_for_fit=True, shared_writes=0,
                atlas_sha256=sha(screen.ATLAS), sources={str(f): sha(f) for f in paths})
    plan['identity_sha256'] = digest(plan)
    path = OUT / ARM / 'plan.json'
    assert not path.exists()
    write(path, plan)
    registry = dict(utc=now(), arms={ARM: dict(path=str(path), identity_sha256=plan['identity_sha256'])},
                    protocol=plan['protocol'], direct_policy=True, candidate_clean_minimum=0, development_only=True)
    registry['identity_sha256'] = digest(registry)
    write(REGISTRY, registry)


class Policy(prior.locked.Policy):
    def __init__(self, runtime, arm):
        super().__init__(runtime, arm)
        assert arm == ARM and runtime.teacher is None
        plan = read(OUT / ARM / 'plan.json')
        self.atlas_hash = plan['atlas_sha256']
        assert sha(screen.ATLAS) == self.atlas_hash
        self.template = screen.train_atlas()

    def action(self, current, seed):
        original = self.runtime.predict_action

        def corrected(obs, action_seed):
            observation, pixels = screen.modify(obs, self.template)
            if self.dest is not None and not getattr(self, 'ipc_preflight_active', False):
                assert (self.dest / 'canonical_start_guard.json').exists()
                row = dict(chunk=self.calls, policy_seed=action_seed, changed_external_pixels=pixels,
                           atlas_sha256=self.atlas_hash)
                with (self.dest / 'external_correction_trace.jsonl').open('a') as log:
                    log.write(json.dumps(row) + '\n')
            return original(observation, action_seed)

        with patch.object(self.runtime, 'predict_action', corrected):
            return super().action(current, seed)


def summarize(registry):
    plan = read(registry['arms'][ARM]['path'])
    anchor = read(endpoint.ANCHOR)
    assert anchor['protocol'] == plan['protocol']
    baseline = [dict(r, arm='v184', success=r['candidate']) for r in anchor['rows']]
    rows, sources = [], {str(endpoint.ANCHOR): sha(endpoint.ANCHOR)}
    for shard in range(7):
        path = OUT / ARM / f'verified_shard{shard}.json'
        proof = read(path)
        slurm_done(proof['job'])
        assert proof['eval_plan_sha256'] == plan['identity_sha256']
        for r in proof['rows']:
            trace = Path(r['metadata']).with_name('external_correction_trace.jsonl')
            with trace.open() as log:
                recorded = [json.loads(line) for line in log]
            assert len(recorded) == r['action_chunks']
            assert all(v['chunk'] == i and v['policy_seed'] == r['policy_seed'] + i
                       and v['atlas_sha256'] == plan['atlas_sha256'] for i, v in enumerate(recorded))
            rows.append(dict(r, modified_chunks=sum(x['changed_external_pixels'] > 0 for x in recorded),
                             first_chunk_pixels=recorded[0]['changed_external_pixels'], trace_sha256=sha(trace)))
        sources[str(path)] = sha(path)
    assert len(rows) == 140 and [r['case_id'] for r in rows] == plan['cases']
    assert all(r[k] == b[k] for r, b in zip(rows, baseline, strict=True) for k in endpoint.IDENTITY)
    results = {}
    for name, n in endpoint.BY_CATEGORY.items():
        pop = [r for r in baseline + rows if r['category'] == name or (name == 'OOD' and r['suite'] == 'plus')]
        assert len(pop) == n * 2
        results[name] = dict(cases=n, success={k: sum(r['success'] for r in pop if r['arm'] == k) for k in (ARM, 'v184')},
                             paired_outcomes=paired(pop, 'v184', ARM), task_95pp=cluster_interval(pop, 'v184', ARM))
    target = OUT / 'paired.json'
    assert not target.exists()
    write(target, dict(utc=now(), results=results, rows={ARM: rows, 'v184': baseline}, sources=sources,
                       original_clean_only=True, fixed_development_only=True, registry=registry['identity_sha256']))
    print(results, flush=True)


def dispatch(job):
    receipt = BASE / 'verified_action_screen.json'
    if not receipt.exists():
        screen.audit(job)
    audit = read(receipt)
    assert audit['job'] == job
    if not audit['eligible_for_development']:
        target = OUT / 'not_run.json'
        assert not target.exists()
        write(target, dict(utc=now(), cause='prespecified fixed clean action error requirement failed'))
        return
    with patch.multiple(prior, BASE=BASE, OUT=OUT, ARMS=(ARM,), REGISTRY=REGISTRY, NODES=NODES,
                        freeze=freeze, summarize=summarize):
        prior.dispatch(job)


def score(arm, shard):
    assert arm == ARM and 0 <= shard <= 6
    with patch.multiple(prior, BASE=BASE, OUT=OUT, ARMS=(ARM,), Policy=Policy):
        prior.score(arm, shard)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='stage', required=True)
    modes.add_parser('dispatch').add_argument('job')
    gpu = modes.add_parser('score')
    gpu.add_argument('arm')
    gpu.add_argument('shard', type=int)
    a = parser.parse_args()
    if a.stage == 'dispatch':
        dispatch(a.job)
    else:
        score(a.arm, a.shard)
