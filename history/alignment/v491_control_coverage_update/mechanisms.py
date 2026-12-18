"""Join verified common failures with their archived physical and privileged diagnostics."""

from collections import Counter, defaultdict

from readback import HERE, PHYSICS, PRIVILEGED, read, sha, write


def classify(trace):
    if trace['first_move_2cm'] is not None:
        return 'first_object_moved'
    if trace['first_bilateral'] is not None:
        return 'bilateral_without_move'
    return 'contact_without_bilateral' if trace['first_contact'] is not None else 'no_contact'


def main():
    report = HERE / 'verified.json'
    coverage = read(report)
    dynamics, components = read(PHYSICS), read(PRIVILEGED)
    assert coverage['inputs'][str(PHYSICS)] == sha(PHYSICS)
    assert coverage['inputs'][str(PRIVILEGED)] == sha(PRIVILEGED)
    inputs = {str(path): sha(path) for path in (report, PHYSICS, PRIVILEGED)}
    for sources in (dynamics['source_sha256'], components['source_hashes']):
        for path, signature in sources.items():
            assert sha(path) == signature
            inputs[path] = signature
    assert components['privileged'] and not components['direct_scores']
    cases = set(coverage['background_including_category_only']['never_solved'])
    traces = {row['case']: row for row in dynamics['rows']}
    assert len(cases) == 23 and cases <= set(traces) & components['pairs'].keys()
    stages, rows = defaultdict(Counter), {}
    for case in sorted(cases):
        trace = traces[case]['query_free']['background']
        conditions = components['pairs'][case]
        assert not trace['success'] and not conditions['native']
        category = classify(trace)
        stages[category].update({arm: int(success) for arm, success in conditions.items()})
        stages[category]['cases'] += 1
        modes = ('clean_translation', 'clean_rotation_gripper', 'clean_xyz_gripper', 'clean_xyz_rotation')
        unique = bool(conditions['full_visual'] and not any(conditions[name] for name in modes))
        stages[category]['only_full_visual'] += int(unique)
        rows[case] = dict(stage=category, reference_first_object=traces[case]['first_moved_object_in_clean_reference'],
                          native_physical_trace=trace, privileged_control=conditions, only_full_visual=unique)
    sums = sum(stages.values(), Counter())
    assert sums['cases'] == 23 and sums['full_visual'] == 18 and sums['clean_xyz_gripper'] == 14
    write(HERE / 'failure_stage_readback.json', dict(inputs=inputs, rows=rows, stages=dict(stages), totals=sums,
          scope='Known failed background cases only. Stage from native v184; clean camera interventions are privileged diagnostics.',
          precedence='As in v445, recorded movement takes precedence over contact; movement does not imply a stable grip.',
          new_rollouts=0, new_fits=0, formal_holdout_opened=False))
    for category in stages:
        print(category, dict(stages[category]))
    print('totals', dict(sums))


if __name__ == '__main__':
    main()
