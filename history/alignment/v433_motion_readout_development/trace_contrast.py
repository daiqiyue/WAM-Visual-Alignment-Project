"""Locate the first actual action change in audited motion and control rollouts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent / 'v398_texture_rank_routing/development/texture_rank_router'
ARMS = ('causal_motion', 'shifted_motion')
BLOCK = 8


def read(path):
    return json.loads(path.read_text())


def trace(directory):
    return [json.loads(line) for line in (directory / 'motion_trace.jsonl').read_text().splitlines()]


def commands(directory):
    array = np.load(directory / 'actions.npy', allow_pickle=False)
    assert array.ndim == 2 and array.shape[1] == 7 and np.isfinite(array).all()
    return array


def first_change(left, right, channels=slice(None)):
    shared = min(len(left), len(right))
    differs = np.flatnonzero(np.any(left[:shared, channels] != right[:shared, channels], axis=1))
    return int(differs[0]) if len(differs) else None


def activation_by_phase(cues):
    phases = ('8–63', '64–191', '192+')
    counts = {phase: Counter(plans=0, active=0, vetoes=0, cells=0) for phase in phases}
    for cue in cues[1:]:
        step = cue['chunk'] * BLOCK
        phase = '8–63' if step < 64 else '64–191' if step < 192 else '192+'
        counts[phase].update(plans=1, active=int(cue['cells'] > 0), vetoes=int(cue['veto']), cells=cue['cells'])
    return counts


def compare_case(case, rows, reference):
    directories = {arm: Path(row['metadata']).parent for arm, row in rows.items()}
    arrays = {arm: commands(directory) for arm, directory in directories.items()}
    cues = {arm: trace(directory) for arm, directory in directories.items()}
    baseline = commands(Path(reference['metadata']).parent)
    true_commands, shifted_commands = (arrays[arm] for arm in ARMS)
    true_cues, shifted_cues = (cues[arm] for arm in ARMS)
    divergence = first_change(true_commands, shifted_commands)
    shared_rgb = 0
    first_shared_active = None
    for true, shifted in zip(true_cues, shifted_cues):
        step = BLOCK * true['chunk']
        if divergence is not None and step > divergence:
            break
        assert true['chunk'] == shifted['chunk'] and true['seed'] == shifted['seed']
        if (true['current_sha'], true['past_sha']) != (shifted['current_sha'], shifted['past_sha']):
            break
        assert (true['cells'], true['veto']) == (shifted['cells'], shifted['veto'])
        shared_rgb += 1
        if true['cells'] and first_shared_active is None:
            first_shared_active = step
    assert shared_rgb >= 1
    first_divergent_block = None if divergence is None else divergence // BLOCK
    return dict(
        case=case,
        category=rows[ARMS[0]]['category'],
        task=rows[ARMS[0]]['task'],
        success={arm: bool(row['success']) for arm, row in rows.items()} | {'v398': bool(reference['success'])},
        steps={arm: len(values) for arm, values in arrays.items()} | {'v398': len(baseline)},
        first_changed_step_against_v398={arm: first_change(value, baseline) for arm, value in arrays.items()},
        first_spatial_layout_action_difference=divergence,
        first_layout_xyz_difference=first_change(true_commands, shifted_commands, slice(0, 3)),
        first_layout_gripper_difference=first_change(true_commands, shifted_commands, slice(6, 7)),
        first_layout_difference_from_shared_rgb_pair=first_divergent_block is not None and first_divergent_block < shared_rgb,
        first_shared_active_step=first_shared_active,
        shared_rgb_plan_prefix=shared_rgb,
        cue_coverage={arm: activation_by_phase(cues[arm]) for arm in ARMS},
    )


def summarize(rows):
    divergences = [r['first_spatial_layout_action_difference'] for r in rows if r['first_spatial_layout_action_difference'] is not None]
    support = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for phase in ('8–63', '64–191', '192+'):
            total = Counter()
            for row in rows:
                total.update(row['cue_coverage'][arm][phase])
            support[arm][phase] = dict(total)
    return dict(
        cases=len(rows),
        candidate_actions_differ_in_common_length=len(divergences),
        median_first_layout_action_difference_step=median(divergences) if divergences else None,
        changed_action_planned_with_same_current_and_previous_image=sum(r['first_layout_difference_from_shared_rgb_pair'] for r in rows),
        successful={label: sum(r['success'][label] for r in rows) for label in (*ARMS, 'v398')},
        support_by_phase=support,
    )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--clean-only', action='store_true')
    args = cli.parse_args()
    suffix = '040' if args.clean_only else '280'
    source = ROOT / f'verified_{suffix}.json'
    payload = read(source)
    assert payload['causal_history_verified'] and payload['new_optimizer_updates'] == 0
    reference = {r['case_id']: r for i in range(1 if args.clean_only else 7)
                 for r in read(REFERENCE / f'verified_shard{i}.json')['rows']}
    by_arm = {arm: {r['case']: r for r in payload['rows'] if r['arm'] == arm} for arm in ARMS}
    assert len(payload['rows']) == 2 * len(reference) == int(suffix)
    assert all(group.keys() == reference.keys() for group in by_arm.values())
    rows = [compare_case(case, {arm: group[case] for arm, group in by_arm.items()}, ref)
            for case, ref in reference.items()]
    labels = sorted({r['category'] for r in rows})
    summaries = {label: summarize([r for r in rows if r['category'] == label]) for label in labels}
    output = dict(
        source_sha256=sha256(source.read_bytes()).hexdigest(),
        step_index='zero-based executed command index',
        scope='audited exposed development traces; equal image hashes checked until actual commands diverge',
        results=summaries,
        rows=rows,
    )
    with (ROOT / f'trace_contrast_{suffix}.json').open('x') as stream:
        json.dump(output, stream, indent=2)
        stream.write('\n')
    print(json.dumps(summaries), flush=True)


if __name__ == '__main__':
    main()
