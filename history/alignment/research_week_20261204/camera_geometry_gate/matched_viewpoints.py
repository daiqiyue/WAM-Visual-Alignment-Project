"""Read the frozen camera comparison at matched physical starts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv

from .camera_closedloop import ARMS, HERE, inputs, verify_records
from .qualify import read, sha, write


OUTPUT = HERE / 'camera_closedloop_results'
CAMERA = 'Camera Viewpoints'
PHYSICS = ('post_warmup_simulator_state_sha256', 'proprio_sha256', 'instruction', 'robot', 'noise_code')


def pair_starts(cases, observations):
    anchors = defaultdict(dict)
    for cid, spec in cases.items():
        assert spec['category'] in ('Clean', CAMERA)
        pair = anchors[(spec['task_index'], spec['init_state_id'])]
        pair.setdefault(spec['category'], []).append(cid)
    assert set(anchors) == {(task, init) for task in range(10) for init in (11, 12)}
    groups = []
    for ids in anchors.values():
        clean, = ids['Clean']
        assert len(ids[CAMERA]) == 2
        for variant in ids[CAMERA]:
            for key in PHYSICS:
                assert observations[clean][key] == observations[variant][key], (clean, variant, key)
            for key in ('raw_float64_sha256', 'state_row_sha256', 'seed'):
                assert cases[clean][key] == cases[variant][key], (clean, variant, key)
            assert observations[clean]['camera_settings'] != observations[variant]['camera_settings'], variant
        assert len({cases[variant]['official_id'] for variant in ids[CAMERA]}) == 2
        groups.append((clean, ids[CAMERA]))
    return groups


def paired_transfer(groups, rows):
    per_actor = {}
    for arm in ARMS:
        clean_success = [(clean, variants) for clean, variants in groups if rows[clean][arm]]
        view_successes = [sum(rows[view][arm] for view in variants) for _, variants in clean_success]
        per_actor[arm] = dict(clean_successful_starts=len(clean_success),
                              viewpoint_trials=2 * len(clean_success), viewpoint_successes=sum(view_successes),
                              both_viewpoints=sum(total == 2 for total in view_successes))
    common = {}
    for arm in ARMS[:-1]:
        anchors = [(clean, views) for clean, views in groups if rows[clean][arm] and rows[clean]['geometry_gate']]
        views = [view for _, variants in anchors for view in variants]
        delta = Counter(rows[view]['geometry_gate'] - rows[view][arm] for view in views)
        common[arm] = dict(physical_starts=len(anchors), viewpoint_trials=len(views),
                           geometry_gate=sum(rows[view]['geometry_gate'] for view in views),
                           comparison=sum(rows[view][arm] for view in views), wins=delta[1], losses=delta[-1])
    return per_actor, common


def recover(cases, identity, threshold, rows):
    observations, choices = {}, {}
    for cid in cases:
        arms = verify_records(cases[cid], identity, threshold)
        assert set(arms) == set(ARMS)
        assert all(rows[cid][arm] == arms[arm]['success'] for arm in ARMS)
        observations[cid] = arms['native']['first']
        appearance = arms['router']['choice']
        gate = arms['geometry_gate']
        assert appearance == gate['geometry_decision']['original']
        changed = appearance != gate['choice']
        assert changed == rows[cid]['changed']
        choices[cid] = dict(appearance=appearance, gate=gate['choice'], changed=changed,
                            score=gate['geometry_decision']['score'], matched_actor=gate['choice'], job=gate['job'])
    return observations, choices


def report(lock, identity, cases):
    table = OUTPUT / 'paired.csv'
    report_path = OUTPUT / 'report.json'
    primary = read(report_path)
    assert primary['lock'] == identity and primary['paired_table'] == sha(table) and primary['scored_trials'] == 240
    with table.open(newline='') as handle:
        records = list(csv.DictReader(handle))
    rows = {row['case']: dict({arm: int(row[arm]) for arm in ARMS}, changed=row['changed'] == 'True') for row in records}
    assert len(records) == len(rows) == len(cases) == 60 and rows.keys() == cases.keys()
    observations, choices = recover(cases, identity, lock['threshold'], rows)
    groups = pair_starts(cases, observations)
    own, common = paired_transfer(groups, rows)
    changed = [dict(case=cid, category=str(cases[cid]['category']), **choice,
                    appearance_success=rows[cid]['router'], geometry_success=rows[cid]['geometry_gate'])
               for cid, choice in choices.items() if choice['changed']]
    for item in changed:
        assert item['appearance'] == 'retrieval' and item['gate'] == 'native' and item['score'] > lock['threshold']
    for category in ('Clean', CAMERA):
        ids = [cid for cid, spec in cases.items() if spec['category'] == category]
        assert len(ids) == primary['groups'][category]['n']
        assert {arm: sum(rows[cid][arm] for cid in ids) for arm in ARMS} == primary['groups'][category]['successes']
        assert sum(choices[cid]['changed'] for cid in ids) == primary['groups'][category]['changed']
    write(OUTPUT / 'matched_viewpoints.json', dict(
        lock=identity, primary=sha(report_path), paired_table=sha(table), physical_starts=len(groups),
        paired_cases=[dict(clean=clean, viewpoints=views) for clean, views in groups],
        retention_after_own_clean_success=own, retention_after_common_clean_success=common,
        changed_choices=changed, choices=choices, new_policy_rollouts=0,
    ))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--verify-pair-layout', action='store_true', help='Check qualification receipts without reading policy outcomes.')
    args = parser.parse_args()
    locked, digest, specs, witnesses, _ = inputs()
    if args.verify_pair_layout:
        pairs = pair_starts(specs, witnesses)
        print(f'{len(pairs)} physical starts, two viewpoints per clean start', flush=True)
    else:
        report(locked, digest, specs)
