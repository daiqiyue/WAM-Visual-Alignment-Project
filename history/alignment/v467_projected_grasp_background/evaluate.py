"""Pair the locked geometric readout on all exposed LIBERO-Plus background cases."""

from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v426_periodic_context_guard.screen import array_hash
from v466_projected_grasp_closedloop import evaluate as clean


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'development'
PLAN = ROOT / 'plan.json'
ARMS = clean.ARMS
SHARDS = (1, 2)
RUNNER = clean.prior.endpoint.RUNNER
read = clean.read


def cohort(clean_plan, archived):
    assert clean_plan['cases'] == list(archived) and len(archived) == 140
    backgrounds = [key for key in clean_plan['cases'] if archived[key]['category'] == 'Background Textures']
    assert len(backgrounds) == len(set(backgrounds)) == 40
    for task in range(10):
        assert sum(archived[key]['task_index'] == task for key in backgrounds) == 4
    return {str(shard): backgrounds[20 * i:20 * (i + 1)] for i, shard in enumerate(SHARDS)}


def freeze():
    assert not PLAN.exists()
    clean_plan = clean.checked()
    cases = cohort(clean_plan, clean.baseline.anchor())
    protocol = RUNNER.reference.checked()[1]
    assert [row['case_id'] for row in protocol['cases']] == clean_plan['cases']
    assert all(r['suite'] == 'plus' for r in select(protocol, 1, cases) + select(protocol, 2, cases))
    sources = (Path(__file__), ROOT / 'GPU.sbatch', ROOT / 'CPU.sbatch', clean.PLAN,
               ROOT / 'fixture.py',
               Path(clean.__file__), Path(RUNNER.__file__), Path(RUNNER.reference.__file__),
               clean.baseline.ANCHOR, clean.baseline.V398,
               *(clean.OUT / arm / 'plan.json' for arm in ARMS))
    p = dict(cases=cases, protocol=protocol['identity_sha256'], clean_plan=clean_plan['identity_sha256'],
             checkpoint=clean_plan['point']['receipt']['sha256'], arms=ARMS,
             eligibility='Both fixed clean arms independently audited. Task-region must preserve all 20 native successes.',
             selection='Every Background Textures case in original exposed protocol order. No policy outcome used.',
             expected_per_arm=40, new_optimizer_updates=0, plus_fit_inputs=0, shared_writes=0,
             formal_holdout_accessed=False, sources={str(f):sha(f) for f in sources})
    p['identity_sha256'] = digest(p)
    for arm in ARMS:
        dest = OUT / arm / 'plan.json'
        dest.parent.mkdir(parents=True, exist_ok=True)
        assert not dest.exists()
        copyfile(clean.OUT / arm / 'plan.json', dest)
    write(PLAN, p)
    print('PROJECTED_BACKGROUND_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in p['sources'].items())
    for arm in ARMS:
        folder = OUT / arm
        assert sha(folder / 'plan.json') == p['sources'][str(clean.OUT / arm / 'plan.json')]
    return p


def select(protocol, shard, cases):
    wanted = set(cases[str(shard)])
    chosen = [r for r in protocol['cases'] if r['case_id'] in wanted]
    assert [r['case_id'] for r in chosen] == cases[str(shard)] and len(chosen) == 20
    return chosen


def gate(p):
    qualification = clean.ROOT / 'verified_clean.json'
    result = read(qualification)
    assert result['plan'] == p['clean_plan'] and result['optimizer_updates'] == 0
    assert len(result['rows']) == 20 and result['totals']['task_region'] == 20
    assert all(r['native'] and r['task_region']['success'] and 'shifted_region' in r for r in result['rows'].values())
    assert all(sha(f) == h for f, h in result['sources'].items())
    return qualification


def qualify():
    p = checked()
    fixture = read(ROOT / 'fixture.json')
    assert fixture['plan'] == p['identity_sha256'] and fixture['source_sha256'] == sha(ROOT / 'fixture.py')
    assert len(fixture['checks']) == 4 and fixture['hooks_restored']
    print('PROJECTED_BACKGROUND_ELIGIBLE', sha(gate(p)), flush=True)


def serve(arm, shard, job=None):
    p = checked()
    gate(p)
    assert arm in ARMS and shard in SHARDS
    actual_score, actual_audit, actual_proof = clean.prior.score, RUNNER.audit, RUNNER.proof
    clean_proof = clean.OUT / arm / 'verified_shard0.json'

    def score_selected(candidate, proxy):
        assert (candidate, proxy) == (arm, 0)
        return actual_score(candidate, shard)

    def audit_selected(proxy, job_id, contract, protocol):
        assert proxy == 0 and protocol['identity_sha256'] == p['protocol']
        return actual_audit(shard, job_id, contract, protocol)

    def cases_for_shard(protocol, index):
        assert index == shard and protocol['identity_sha256'] == p['protocol']
        return select(protocol, index, p['cases'])

    def proof(index):
        if index == 0:
            return clean_proof
        return actual_proof(index)

    # Reuse the qualified policy wrapper. The scope overrides live only in this process.
    with (patch.multiple(clean, ROOT=ROOT, OUT=OUT),
          patch.object(clean.prior, 'score', score_selected),
          patch.multiple(RUNNER, audit=audit_selected, proof=proof),
          patch.object(RUNNER.reference, 'cases_for_shard', cases_for_shard)):
        clean.serve(arm, 0, job)


def traces(row, ref, field, arm):
    keys = ('checkpoint_sha256', 'protocol_sha256', 'task_index', 'category', 'policy_seed', 'init_state_id')
    assert all(row[k] == ref[k] for k in keys) and row['category'] == 'Background Textures'
    current, old = (Path(r['metadata']).parent for r in (row, ref))
    candidate_start, native_start = (read(d / 'canonical_start_guard.json') for d in (current, old))
    assert candidate_start['passed'] and native_start['passed'] and candidate_start['actual'] == native_start['actual']
    actual, original = current / 'actions.npy', old / 'actions.npy'
    assert sha(actual) == row['executed_action_array_sha256'] and sha(original) == ref['executed_action_array_sha256']
    commands, native = (np.load(f, allow_pickle=False) for f in (actual, original))
    notes = current / 'projected_trace.jsonl'
    trace, actions = ([json.loads(line) for line in f.read_text().splitlines()] for f in (notes, current / 'action_trace.jsonl'))
    cells = int(np.count_nonzero(field.weights(candidate_start['actual']['instruction'], arm == 'shifted_region')))
    assert len(trace) == len(actions) == (len(commands) + 7) // 8
    for i, (item, runner) in enumerate(zip(trace, actions, strict=True)):
        assert (item['chunk'], item['seed'], item['cells']) == (i, row['policy_seed'] + i, cells)
        assert (item['chunk'], item['seed']) == (runner['chunk'], runner['video_seed'])
        issued = np.asarray(item['sent'], dtype=commands.dtype)
        assert item['action_sha256'] == runner['action_sha256'] == array_hash(issued)
        sent = commands[8*i:8*(i+1)].copy()
        sent[:, 6] = sent[:, 6] < 0
        np.testing.assert_array_equal(sent, issued[:len(sent)])
    if not cells:
        np.testing.assert_array_equal(commands, native)
        assert row['success'] == ref['success']
    common = min(len(commands), len(native))
    different = np.flatnonzero(np.any(commands[:common] != native[:common], axis=1))
    return dict(success=bool(row['success']), steps=len(commands), cells=cells, metadata=row['metadata'],
                trace_sha256=sha(notes), full_blocks=len(commands)//8,
                first_changed_command=int(different[0]) if len(different) else None)


def compare():
    p = checked()
    clean_proof = gate(p)
    ref = clean.baseline.anchor()
    best = {row['case']:row for row in read(clean.baseline.V398)['rows']}
    field = clean.probe.cue.CleanExternalCue()
    sources = {str(clean_proof):sha(clean_proof)}
    rows = {}
    for arm in ARMS:
        branch = OUT / arm
        for index in SHARDS:
            source = branch / f'verified_shard{index}.json'
            results = read(source)
            slurm_done(results['job'])
            assert results['eval_plan_sha256'] == read(branch / 'plan.json')['identity_sha256']
            assert [r['case_id'] for r in results['rows']] == p['cases'][str(index)]
            sources[str(source)] = sha(source)
            for r in results['rows']:
                key = r['case_id']
                old = ref[key]
                base = rows.setdefault(key, dict(task=r['task_index'], native=bool(old['success']), v398=bool(best[key]['success'])))
                base[arm] = traces(r, old, field, arm)
    assert len(rows) == p['expected_per_arm']
    totals = {arm:sum(row[arm]['success'] for row in rows.values()) for arm in ARMS}
    totals.update({key:sum(row[key] for row in rows.values()) for key in ('native', 'v398')})
    pairs = {}
    for variant, baseline in ((ARMS[0], 'native'), (ARMS[0], ARMS[1]), (ARMS[1], 'native')):
        scores = [(key, row[variant]['success'], row[baseline] if baseline == 'native' else row[baseline]['success'])
                  for key, row in rows.items()]
        pairs[f'{variant}_vs_{baseline}'] = dict(gains=[k for k, a, b in scores if a and not b],
                                                losses=[k for k, a, b in scores if b and not a])
    dest = ROOT / 'verified.json'
    assert not dest.exists()
    write(dest, dict(plan=p['identity_sha256'], scope='40 exposed LIBERO-Plus Background Textures cases',
                     totals=totals, paired=pairs, sources=sources, rows=rows, new_optimizer_updates=0))
    print('PROJECTED_BACKGROUND_VERIFIED', totals, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    sub.add_parser('freeze')
    sub.add_parser('qualify')
    sub.add_parser('compare')
    for mode in ('score', 'audit'):
        cmd = sub.add_parser(mode)
        cmd.add_argument('arm', choices=ARMS)
        cmd.add_argument('shard', type=int, choices=SHARDS)
        if mode == 'audit':
            cmd.add_argument('job')
    args = vars(cli.parse_args())
    {'freeze':freeze, 'qualify':qualify, 'compare':compare, 'score':serve, 'audit':serve}[args.pop('stage')](**args)
