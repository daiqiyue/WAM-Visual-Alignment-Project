"""Summarize paired outcomes and command changes in the audited interventions."""

from statistics import median

import numpy as np

from v33.common import now, sha, write

from .probe import BASE, CONDITIONS, checked, history, read


def summarize():
    plan = checked()
    source = BASE / 'verified.json'
    result = read(source)
    assert result['plan'] == plan['identity_sha256'] and result['actual_continuations'] == 48
    assert result['privileged'] and result['optimizer_updates'] == result['scored_rollouts'] == 0
    parent = history()
    translation, other = [condition[0] for condition in CONDITIONS]
    cases = result['pairs']
    assert len(cases) == 24 and all(not row['native'] for row in cases.values())
    groups = dict(translation_only=[], rotation_gripper_only=[], both_treatments=[], neither_treatment=[])
    for case, row in cases.items():
        left, right = row[translation], row[other]
        key = {(True, False): 'translation_only', (False, True): 'rotation_gripper_only',
               (True, True): 'both_treatments', (False, False): 'neither_treatment'}[left, right]
        assert row['full_visual'] == parent[case]['success']
        groups[key].append(case)
    breakdown = {}
    for name, _, _ in CONDITIONS:
        arm_rows = [group[name] for group in result['rows'].values()]
        successful = [row for row in arm_rows if row['success']]
        changed = dict(translation=0, rotation=0, gripper=0)
        total_commands = 0
        for row in arm_rows:
            assert sha(row['witness']) == row['witness_sha256']
            length = row['final_step'] - row['branch_step']
            with np.load(row['witness'], allow_pickle=False) as source_plans:
                delta = source_plans['native'].reshape(-1, 7)[:length] != source_plans['clean'].reshape(-1, 7)[:length]
            for field, cols in [('translation', slice(0, 3)), ('rotation', slice(3, 6)), ('gripper', slice(6, 7))]:
                changed[field] += int(np.count_nonzero(np.any(delta[:, cols], axis=1)))
            total_commands += length
        breakdown[name] = dict(success=len(successful), total=len(arm_rows),
                               recovered_among_full_visual_success=sum(parent[row['case']]['success'] for row in successful),
                               success_step_median=median(row['final_step'] for row in successful) if successful else None,
                               divergent_commands_in_source_plans=changed, measured_commands=total_commands)
    proof = dict(utc=now(), paired_groups=groups, conditions=breakdown, evidence=str(source), evidence_sha256=sha(source),
                 privileged_no_benchmark=True, neither_partial_but_full_visual=[case for case in groups['neither_treatment']
                                                                                if parent[case]['success']])
    target = BASE / 'mechanism_summary.json'
    assert not target.exists()
    write(target, proof)
    print('COMMAND_COMPONENTS_SUMMARIZED', {k: len(v) for k, v in groups.items()}, flush=True)


if __name__ == '__main__':
    summarize()
