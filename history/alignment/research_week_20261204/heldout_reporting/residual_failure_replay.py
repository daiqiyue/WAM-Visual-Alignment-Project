"""Locate residual failure stages on the already exposed order-zero panel."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from research_week_20261204.independent_failure_physics import replay as archived


HERE = Path(__file__).resolve().parent
PLAN = HERE / 'residual_failure_replay_lock.json'
ARMS = ('native', 'router')


def witness_key(case, first):
    return (case['task_index'], case['raw_float64_sha256'], first['post_warmup_simulator_state_sha256'],
            first['proprio_sha256'], first['instruction'])


def freeze():
    report = HERE / 'confirmation_results/verified.json'
    reference_lock = HERE / 'order_replication_lock.json'
    verified, reference = archived.read(report), archived.read(reference_lock)
    assert verified['lock'] == reference['parent'] and verified['true_rollouts'] == 480
    assert verified['plus_training_inputs'] == 0
    by_id = {r['case']: r for r in verified['rows']}
    assert len(by_id) == 160 and set(by_id) == set(reference['cases'])
    clean = {}
    for case, row in by_id.items():
        if row['category'] == 'Clean':
            key = witness_key(reference['cases'][case]['case'], reference['references'][case]['first'])
            assert key not in clean
            clean[key] = case
    failures = {}
    for case, row in by_id.items():
        if row['category'] != 'Clean' and not row['router']:
            key = witness_key(reference['cases'][case]['case'], reference['references'][case]['first'])
            failures[case] = clean.get(key)
    ood = verified['results']['OOD all seven']
    assert len(failures) == ood['n'] - ood['successes']['router']
    originals = archived.ALIGN
    sources = {Path(__file__), report, reference_lock, HERE / 'RESIDUAL_FAILURE_REPLAY.sbatch',
               HERE / 'residual_failure_replay_protocol.md', Path(archived.__file__), Path(archived.original.__file__),
               originals / 'expanded_plus/environment.py', originals / 'evaluation_exposure/smoke_layout_reset.py',
               originals / 'v149_background_contact_replay/replay.py',
               originals / 'vendor/LIBERO-plus/libero/libero/envs/env_wrapper.py'}
    cases = {}
    for case in sorted(set(failures) | {anchor for anchor in failures.values() if anchor is not None}):
        witness = reference['references'][case]
        tapes = {}
        for arm in ARMS:
            receipt = Path(witness['files'][arm])
            result = archived.read(receipt)
            assert archived.sha(receipt) == reference['sources'][str(receipt)]
            assert result['execution'] == verified['lock'] and result['condition'] == arm
            assert result['case'] == case and result['first'] == witness['first']
            assert result['success'] == by_id[case][arm]
            actions, initial = [receipt.with_name(name + '.npy') for name in ('actions', 'initial_sim_state')]
            assert all(archived.sha(path) == result['assets'][path.name] for path in (actions, initial))
            sources.update((receipt, actions, initial))
            tapes[arm] = dict(receipt=str(receipt), actions=str(actions), initial=str(initial),
                              key=[result['assets']['actions.npy'], result['first']['post_warmup_simulator_state_sha256'],
                                   int(result['success'])])
        cases[case] = dict(spec=reference['cases'][case]['case'], orders={'0': tapes})
    distinct = sum(len({tuple(cmd['key']) for cmd in item['orders']['0'].values()}) for item in cases.values())
    payload = dict(sources={str(path): archived.sha(path) for path in sorted(sources)},
                   cases=cases, failed_to_anchor=failures, distinct_replays=distinct,
                   new_policy_rollouts=0, new_training_inputs=0, prior_outcomes_used_for_diagnosis=True)
    archived.write(PLAN, payload)
    print('Locked failed starts, exact pairs, distinct commands', len(failures),
          sum(anchor is not None for anchor in failures.values()), distinct, flush=True)


def report(root):
    plan = archived.checked()
    identity = archived.sha(PLAN)
    cases = {}
    for shard in range(archived.SHARDS):
        for cid in sorted(plan['cases'])[shard::archived.SHARDS]:
            path = root / f'shard_{shard}' / f'{cid}.json'
            result = archived.read(path)
            assert result['case'] == cid and result['plan'] == identity
            cases[cid] = result
    assert sum(case['distinct_commands'] for case in cases.values()) == plan['distinct_replays']
    buckets = defaultdict(Counter)
    rows = []
    for cid, anchor in plan['failed_to_anchor'].items():
        controls = cases[cid]['outputs']['0']
        category = plan['cases'][cid]['spec']['category']
        router = controls['router']
        assert router['outcome'] == 0
        success_on_clean = bool(cases[anchor]['outputs']['0']['router']['outcome']) if anchor is not None else None
        flags = archived.failure_flags(router)
        missing_goals = []
        for condition in router['predicates']:
            if condition['at_end']:
                continue
            _, subject, *_ = condition['goal']
            observed = router['subjects'].get(subject, {})
            missing_goals.append(dict(goal=condition['goal'], had_been_achieved=condition['first_true_step'] is not None,
                                      movable=observed.get('movable', False),
                                      sustained_contact=observed.get('sustained_bilateral_closed_step') is not None,
                                      moved_2cm=observed.get('moves_two_cm_step') is not None))
        strata = ['all', category, 'native succeeded' if controls['native']['outcome'] else 'both failed']
        if success_on_clean:
            strata.append('exact clean succeeded')
        for label in strata:
            buckets[label].update(flags)
            buckets[label]['unsatisfied_goals'] += len(missing_goals)
            buckets[label]['unsatisfied_goals_moved_and_contacted'] += sum(g['sustained_contact'] and g['moved_2cm']
                                                                        for g in missing_goals)
        rows.append(dict(case=cid, category=category, exact_clean_case=anchor, clean_success=success_on_clean,
                         native_success=bool(controls['native']['outcome']), flags=flags, final_missing=missing_goals))
    archived.write(root / 'verified.json', dict(plan=identity, failures=rows, groups=buckets,
                                                distinct_replays=plan['distinct_replays'], new_policy_rollouts=0,
                                                new_training_inputs=0))
    print('Verified archived replay and residual failure stages', buckets['all'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'replay', 'report'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--shard', type=int, choices=range(archived.SHARDS))
    args = parser.parse_args()
    with patch.object(archived, 'PLAN', PLAN):
        if args.mode == 'freeze':
            freeze()
        elif args.mode == 'replay':
            archived.replay(args.shard, args.out)
        else:
            report(args.out)
