"""Reconcile the simulator's task order with the clean retrieval index."""

from collections import Counter, defaultdict

from probe import CLEAN, HERE, LOCK, OFFICIAL, RESULT, WITNESS, digest, output, text


def main():
    result = text(RESULT)
    assert result['lock'] == digest(LOCK) and result['official'] == digest(OFFICIAL)
    assert result['readiness'] == digest(WITNESS) and not result['policy_rollouts'] and not result['optimizer_updates']
    canonical = text(CLEAN)['instruction_map']
    case_catalogue = {row['case_id']: row for row in text(OFFICIAL)['cases']}
    crosswalk = {}
    clean_counts = Counter()
    for row in result['rows']:
        if row['category'] == 'Clean':
            case = case_catalogue[row['case']]
            label = canonical[row['instruction']]
            assert case['task_index'] == row['expected'] and case['category'] == 'Clean'
            assert crosswalk.setdefault(case['task_index'], label) == label
            clean_counts[case['task_index']] += 1
    assert len(crosswalk) == 10 and set(crosswalk.values()) == set(range(10)) and set(clean_counts.values()) == {2}

    groups = defaultdict(Counter)
    cases = []
    for row in result['rows']:
        expected_index = crosswalk[row['expected']]
        prediction = row['matched']
        outcome = 'undecided' if prediction is None else 'correct' if prediction == expected_index else 'incorrect'
        groups[row['category']][outcome] += 1
        cases.append(dict(case=row['case'], category=row['category'], official_task_index=row['expected'],
                          expected_retrieval_index=expected_index, predicted_retrieval_index=prediction, outcome=outcome))

    path = HERE / 'verified_index_compatibility.json'
    output(path, dict(first_readback=digest(RESULT), scope='Index validation only, with the resolver and its original '
                      'predictions held fixed. The crosswalk uses exact clean instructions and serves only as an evaluation label.',
                      clean_index_source=digest(CLEAN), rule_lock=digest(LOCK), correction_source=digest(HERE / 'verify_task_ids.py'),
                      official_to_retrieval_index=crosswalk, groups=groups, cases=cases,
                      ready=all(row['outcome'] == 'correct' for row in cases), policy_rollouts=0, optimizer_updates=0))
    print(dict(groups))


if __name__ == '__main__':
    main()
