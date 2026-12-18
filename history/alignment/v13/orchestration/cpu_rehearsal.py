"""Replay new reporting guards on real old artifacts; this is no v13 rollout."""
import copy
import datetime
import json
from pathlib import Path
import tempfile
from .common import BASE, HERE, PARENT, pipeline, read, write_new, sha, ROOT
from .audit import audit_case, paired, references


def main():
    plan, frozen = pipeline()
    previous, rows, observed = references()
    assert previous['cases'] == plan['cases'] and len(rows) == 60
    pairs = [paired(observed['memory_consistency', c['case_id']],
                    observed['action_readout_consistency', c['case_id']], c, 'memory_consistency')
             for c in previous['cases']]
    assert len(pairs) == 30
    rates = {}
    for mode in ['memory_consistency', 'action_readout_consistency']:
        for suite in ['clean', 'plus']:
            selected = [r for r in rows if r['model'] == mode and r['suite'] == suite]
            rates[mode + ':' + suite] = dict(successes=sum(r['success'] for r in selected), trials=len(selected))
    assert rates['memory_consistency:clean']['successes'] == 8
    assert rates['action_readout_consistency:plus']['successes'] == 11

    # Deliberately corrupted temporary copies exercise actual reset/RNG guards.
    # Old artifacts are only read. These are guard tests, never policy results.
    model = previous['models'][0]; case = previous['cases'][0]
    source = PARENT / 'outputs/matched1000_attempt0' / model['mode'] / 'seed0' / case['suite'] / case['case_id']
    rejected = []
    for fault in ['counter', 'cache', 'reset_seed', 'chunk_seed']:
        with tempfile.TemporaryDirectory(prefix='cosmos_v13_CPU_guard_') as temporary:
            out = Path(temporary); dest = out / case['suite'] / case['case_id']; dest.mkdir(parents=True)
            changed = 'action_trace.jsonl' if fault == 'chunk_seed' else 'reset.json'
            for path in source.iterdir():
                if path.is_file() and path.name != changed: (dest / path.name).symlink_to(path.resolve())
            if fault == 'chunk_seed':
                trace = [json.loads(line) for line in (source / changed).read_text().splitlines()]
                trace[0]['action_seed'] += 1
                (dest / changed).write_text(''.join(json.dumps(t) + '\n' for t in trace))
            else:
                reset = read(source / changed)
                key = {'counter': 'counter', 'cache': 'reference_cache_entries_after', 'reset_seed': 'RNG_seed'}[fault]
                reset[key] += 1; (dest / changed).write_text(json.dumps(reset))
            try: audit_case(previous, model, out, case)
            except AssertionError: rejected.append(fault)
            else: raise AssertionError('Corrupted artifact accepted: ' + fault)
    a = observed['memory_consistency', case['case_id']]
    b = observed['action_readout_consistency', case['case_id']]
    for fault in ['physical_start', 'first_input']:
        corrupt = copy.deepcopy(b)
        if fault == 'physical_start': corrupt['state'][1] += .01
        else: corrupt['inputs']['image_sha256'] = 'incorrect_test_hash'
        try: paired(a, corrupt, case, 'memory_consistency')
        except AssertionError: rejected.append(fault)
        else: raise AssertionError('Unpaired artifact accepted: ' + fault)
    assert len(rejected) == 6
    assert not any((BASE / 'evidence' / f'{phase}_job.json').exists() for phase in ['smoke', 'full', 'evaluation'])
    proof = dict(status='completed_CPU_reference_replay_not_v13_policy_evaluation',
                 checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 pipeline_sha256=frozen['identity_sha256'], actual_reference_trials_reaudited=60,
                 actual_reference_start_pairs_reaudited=30, reproduced_reference_rates=rates,
                 synthetic_corruption_guards_rejected=rejected,
                 new_policy_trials=0, GPU_used=False, new_GPU_jobs=0,
                 scope='Real old artifacts test the new CPU reporting path. Synthetic fault tests are not new simulator trials. V13 neural evaluation remains not run.',
                 source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), HERE / 'audit.py']})
    write_new(HERE / 'evidence/CPU_reference_rehearsal.json', proof)
    print(json.dumps(proof), flush=True)


if __name__ == '__main__': main()
