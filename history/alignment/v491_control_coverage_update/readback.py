"""Bound selection among scored complete policies and localize common failures."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE = ROOT / 'v445_archived_policy_coverage/completed.json'
PHYSICS = ROOT / 'v208_query_free_background_mechanics/verified_mechanics.json'
PRIVILEGED = ROOT / 'v434_background_gripper_and_rotation/paired_summary.json'
CLEAN = 'Clean'
BACKGROUND = 'Background Textures'
PLUS = 'Plus'
GROUPS = (CLEAN, 'Light Conditions', BACKGROUND, 'Sensor Noise', PLUS)


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, item):
    with path.open('x') as stream:
        json.dump(item, stream, indent=2, allow_nan=False)
        stream.write('\n')


def audited(path, sources):
    value = read(path)
    sources[str(path)] = sha(path)
    for name, signature in value['sources'].items():
        assert sha(name) == signature, name
        sources[name] = signature
    return value


def indexed(rows):
    output = {r['case']: r for r in rows}
    assert len(output) == len(rows)
    return output


def summarize(cases, arms, baseline):
    wins = {name: {case for case in cases if outcomes[case]} for name, outcomes in arms.items()}
    oracle = set.union(*wins.values())
    by_limit = {}
    for k in (1, 2, 3):
        best, tied = -1, []
        for choice in combinations(wins, k):
            size = len(set.union(*(wins[name] for name in choice)))
            if size > best:
                best, tied = size, []
            if size == best:
                tied.append(choice)
        by_limit[str(k)] = dict(successes=best, ties=len(tied), first_best=tied[0])
    return dict(cases=len(cases), covered=len(oracle), best_by_policy_count=by_limit,
                never_solved=sorted(cases - oracle),
                successes_vs_baseline={name: dict(successes=len(covered), gains=sorted(covered - wins[baseline]),
                                                losses=sorted(wins[baseline] - covered)) for name, covered in wins.items()})


def main():
    anchor = read(ARCHIVE)
    original = anchor['matrix']
    assert len(original) == anchor['claims']['measured_policy_count'] == 14
    native, baseline = original['v184'], original['v398']
    cases = set(native)
    assert len(cases) == 140 and all(set(arm) == cases for arm in original.values())
    sources = {str(p): sha(p) for p in (Path(__file__), ARCHIVE, PHYSICS, PRIVILEGED)}
    records = {}

    data = audited(ROOT / 'v462_gripper_only_retrieval/paired_development.json', sources)
    assert data['complete_development_protocol'] and data['through_shard'] == 6 and not data['formal_holdout_accessed']
    records.update({f'v462_{arm}': {case: dict(row, success=row[arm]) for case, row in indexed(data['rows']).items()}
                    for arm in ('matched_gripper', 'shifted_gripper')})
    for arm in ('early_exterior', 'early_wrist'):
        directory = ROOT / 'v486_early_camera_reliability/development' / arm
        clean_path = directory / 'verified_clean.json'
        clean = read(clean_path)
        source = directory / 'verified_shard0.json'
        assert sha(source) == clean['source_sha256']
        sources.update({str(clean_path): sha(clean_path), str(source): sha(source)})
        plus = audited(directory / 'direct_plus.json', sources)
        assert clean['plan'] == plus['plan'] and len(clean['rows']) == 20 and len(plus['rows']) == 120
        records[f'v486_{arm}'] = indexed(clean['rows'] + plus['rows'])
    refresh = audited(ROOT / 'v487_grasp_transition_refresh/paired_final.json', sources)
    assert not refresh['formal_holdout_opened'] and len(refresh['rows']) == 140
    for arm in ('before_grasp', 'after_grasp'):
        records[f'v487_{arm}'] = {case: dict(row, success=row[arm]) for case, row in refresh['rows'].items()}
    reference_case = records['v487_before_grasp']
    assert set(reference_case) == cases
    category = {case: row['category'] for case, row in reference_case.items()}
    assert Counter(category.values()) == {CLEAN: 20, 'Light Conditions': 40, BACKGROUND: 40, 'Sensor Noise': 40}
    unique = {}
    for arm, rows in records.items():
        assert set(rows) == cases
        for case, row in rows.items():
            assert row['native'] == native[case] and row['category'] == category[case]
            if 'v398' in row:
                assert row['v398'] == baseline[case]
            assert isinstance(row['success'], bool)
        unique[arm] = {case: row['success'] for case, row in rows.items()}

    all_arms = dict(original, **unique)
    assert len(all_arms) == 20
    reports = {}
    for group in GROUPS:
        subset = {case for case in cases if category[case] == group or group == PLUS and category[case] != CLEAN}
        past = summarize(subset, original, 'v398')
        now = summarize(subset, all_arms, 'v398')
        assert past['covered'] == anchor['synopsis'][group]['successful_any']
        gained = set(past['never_solved']) - set(now['never_solved'])
        reports[group] = dict(**now, previous_covered=past['covered'], newly_covered=sorted(gained),
                              newly_covering={case: [arm for arm, wins in unique.items() if wins[case]] for case in sorted(gained)})

    background_arms = dict(all_arms)
    background = {case for case in cases if category[case] == BACKGROUND}
    for version, filename in (('v467','v467_projected_grasp_background/verified.json'),
                              ('v475','v475_edge_gated_joint_policy/verified_background.json')):
        local = audited(ROOT / filename, sources)
        assert set(local['rows']) == background
        for arm in ('task_region','shifted_region'):
            for case, row in local['rows'].items():
                assert row['native'] == native[case] and row['v398'] == baseline[case]
                assert isinstance(row[arm]['success'], bool)
            background_arms[f'{version}_{arm}'] = {case: row[arm]['success'] for case, row in local['rows'].items()}
    extra = summarize(background, background_arms, 'v398')
    old_common = set(anchor['synopsis'][BACKGROUND]['failed_all'])
    unresolved = set(extra['never_solved'])
    assert unresolved <= old_common
    report = dict(inputs=sources, full_policies=len(all_arms), background_only_policies=len(background_arms)-len(all_arms),
                  groups=reports, background_including_category_only=extra,
                  older_background_common_failures=sorted(old_common), new_background_rescues=sorted(old_common-unresolved),
                  direct_new_rollouts=0, optimizer_updates=0, formal_holdout_opened=False,
                  interpretation='Outcome selection is a hindsight bound on choosing one complete stored policy. '
                                 'It says nothing about the upper bound of a new policy or within-episode interventions.')
    write(HERE/'verified.json', report)
    for group, detail in reports.items():
        print(group, detail['covered'], detail['cases'], 'previous', detail['previous_covered'],
              'new cases', detail['newly_covering'], 'top 2/3', detail['best_by_policy_count']['2']['successes'], detail['best_by_policy_count']['3']['successes'])
    print('All scored background alternatives', extra['covered'], extra['cases'])


if __name__ == '__main__':
    main()
