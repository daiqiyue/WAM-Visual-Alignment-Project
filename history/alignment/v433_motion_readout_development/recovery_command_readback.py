"""Audit same-state clean/Plus predictions after the previous translation repair."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'v419_background_command_components' / 'verified.json'
TARGET = ROOT / 'recovery_command_readback.json'
SWITCH = 64
WINDOW = 64
BLOCK = 8
GROUPS = ('translation_recovered', 'full_visual_only', 'neither_recovered')


def read_actions(row):
    for path, hash_field in ((row['witness'], 'witness_sha256'), (row['actions'], 'actions_sha256')):
        assert sha256(Path(path).read_bytes()).hexdigest() == row[hash_field]
    with np.load(row['witness'], allow_pickle=False) as fixture:
        original = fixture['native']
        clean = fixture['clean']
    sent = np.load(row['actions'], allow_pickle=False)
    assert original.shape == clean.shape == (len(row['seeds']), BLOCK, 7)
    assert sent.shape == (row['final_step'] - SWITCH, 7)
    assert np.isin(original[..., 6], [-1, 1]).all() and np.isin(clean[..., 6], [-1, 1]).all()
    return original.reshape(-1, 7), clean.reshape(-1, 7), sent


def stats(original, clean):
    diff = original - clean
    grip = np.flatnonzero(diff[:, 6])
    first = SWITCH + int(grip[0]) if len(grip) else None
    return dict(
        planned_commands=len(original),
        rotation_command_rms=float(np.sqrt(np.mean(np.square(diff[:, 3:6])))),
        xyz_command_rms=float(np.sqrt(np.mean(np.square(diff[:, :3])))),
        gripper_commands_disagree=len(grip),
        first_gripper_disagreement=first,
    )


def run():
    source = SOURCE.read_bytes()
    study = json.loads(source)
    assert study['privileged'] and study['scored_rollouts'] == 0
    assert len(study['rows']) == 24 and study['actual_continuations'] == 48
    rows = []
    for case, arms in study['rows'].items():
        translation = arms['clean_translation']
        other = arms['clean_rotation_gripper']
        assert translation['branch_step'] == other['branch_step'] == SWITCH
        original, clean, sent = read_actions(translation)
        other_original, other_clean, other_sent = read_actions(other)
        np.testing.assert_array_equal(original[:BLOCK], other_original[:BLOCK])
        np.testing.assert_array_equal(clean[:BLOCK], other_clean[:BLOCK])
        np.testing.assert_array_equal(sent[:, :3], clean[:len(sent), :3])
        np.testing.assert_array_equal(sent[:, 3:], original[:len(sent), 3:])
        np.testing.assert_array_equal(other_sent[:, :3], other_original[:len(other_sent), :3])
        np.testing.assert_array_equal(other_sent[:, 3:], other_clean[:len(other_sent), 3:])
        assert len(sent) >= WINDOW and not other['success']
        pair = study['pairs'][case]
        assert not pair['native'] and pair['clean_translation'] == translation['success']
        group = GROUPS[0] if translation['success'] else GROUPS[1] if pair['full_visual'] else GROUPS[2]
        rows.append(dict(case=case, group=group, first_shared_plan=stats(original[:BLOCK], clean[:BLOCK]),
                         first_64_commands=stats(original[:WINDOW], clean[:WINDOW]),
                         whole_translation_repair_rollout=stats(original[:len(sent)], clean[:len(sent)])))
    summary = {}
    for group in GROUPS:
        selected = [r for r in rows if r['group'] == group]
        summary[group] = dict(cases=len(selected), windows={})
        for window in ('first_shared_plan', 'first_64_commands', 'whole_translation_repair_rollout'):
            windows = [r[window] for r in selected]
            summary[group]['windows'][window] = dict(
                any_gripper_disagreement=sum(bool(r['gripper_commands_disagree']) for r in windows),
                median_gripper_disagreement_fraction=median(r['gripper_commands_disagree'] / r['planned_commands'] for r in windows),
                median_rotation_command_rms=median(r['rotation_command_rms'] for r in windows),
                median_xyz_command_rms=median(r['xyz_command_rms'] for r in windows),
            )
    assert [summary[group]['cases'] for group in GROUPS] == [5, 14, 5]
    result = dict(source=str(SOURCE), source_sha256=sha256(source).hexdigest(), new_rollouts=0,
                  scope='Same-state raw and matched-clean predictions on archived translation repair paths. '
                        'Groups use historical outcomes and provide descriptive evidence only. '
                        'The first shared plan is identical between the two mixed action conditions before their trajectories diverge.',
                  switch_step=SWITCH, fixed_followup_steps=WINDOW, results=summary, rows=rows)
    with TARGET.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()
