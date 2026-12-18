"""Compare the pose-only prior with native first chunks at matched simulator starts."""

import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from v6.data import Windows
from v33.common import ROOT, now, sha, write
from v124_future_noise_medoid.consensus import normalized_actions

from .audit_cpu import BASE
from .retrieval import blend, fit


def observed(row):
    path = Path(row['metadata'])
    assert sha(path) == row['metadata_sha256']
    metadata = json.loads(path.read_text())
    assert metadata['status'] == 'completed' and metadata['reset_and_all_chunk_seeds_verified']
    assert not metadata['exceptions'] and metadata['steps'] >= 8
    directory = path.parent
    action_file = directory / 'actions.npy'
    assert sha(action_file) == row['executed_action_array_sha256']
    executed = np.load(action_file, allow_pickle=False)
    assert executed.shape == (int(row['steps']), 7) and np.isfinite(executed[:8]).all()
    with (directory / 'action_trace.jsonl').open() as stream:
        trace = json.loads(stream.readline())
    seed = int(row['policy_seed'])
    assert trace['chunk'] == 0 and trace['video_seed'] == seed and trace['action_seed'] == seed + 1
    with np.load(directory / 'first_current_before_guard.npz', allow_pickle=False) as observation:
        proprio = observation['proprio'].copy()
        instruction = str(observation['instruction'].item()).strip().lower()
    return proprio, instruction, np.load(directory / 'initial_sim_state.npy', allow_pickle=False), seed, executed[:8]


def rms(current, ref, stats):
    left, right = (normalized_actions(action, stats)[:4, :6] for action in (current, ref))
    return float(np.sqrt(np.mean((left - right) ** 2)))


def run():
    train = Windows('train')
    banks = fit(train)
    source = ROOT / 'alignment/v100_native_relation_evaluation/full_results/rollouts.csv'
    with source.open(newline='') as stream:
        native = [row for row in csv.DictReader(stream) if row['arm'] == 'none']
    clean = {(row['task_index'], row['init_state_id']): observed(row) for row in native if row['suite'] == 'clean'}
    assert len(clean) == 20
    rows = []
    for row in native:
        if row['suite'] != 'plus':
            continue
        prior_pose, prior_instruction, sim, prior_seed, action = clean[row['task_index'], row['init_state_id']]
        pose, instruction, plus_sim, seed, perturbed = observed(row)
        assert np.array_equal(pose, prior_pose) and np.array_equal(sim, plus_sim) and instruction == prior_instruction and seed == prior_seed
        prior, finding = banks[instruction].predict(pose, None)
        clean_distance = rms(action, prior, train.stats)
        plus_distance = rms(perturbed, prior, train.stats)
        old_drift = rms(perturbed, action, train.stats)
        new_drift = rms(blend(perturbed, prior, .125, train.stats), action, train.stats)
        rows.append(dict(case_id=row['case_id'], task_index=int(row['task_index']), category=row['category'],
                         clean_native_to_prior=clean_distance, Plus_native_to_prior=plus_distance,
                         Plus_native_to_clean_native=old_drift, fixed_small_blend_to_clean_native=new_drift,
                         eligible_training_demos=finding['nearest_episodes']))
    assert len(rows) == 120
    summary = {}
    for category in ('Light Conditions', 'Background Textures', 'Sensor Noise'):
        current = [r for r in rows if r['category'] == category]
        assert len(current) == 40
        summary[category] = dict(
            clean_native_to_prior_median_rms=median(r['clean_native_to_prior'] for r in current),
            Plus_native_to_prior_median_rms=median(r['Plus_native_to_prior'] for r in current),
            Plus_farther_than_clean=sum(r['Plus_native_to_prior'] > r['clean_native_to_prior'] for r in current),
            fixed_blend_reduces_RMS_to_clean=sum(r['fixed_small_blend_to_clean_native'] < r['Plus_native_to_clean_native'] for r in current),
        )
    write(BASE / 'development_first_chunk_support.json', dict(utc=now(), source_sha256=sha(source), results=rows, summary=summary,
          scope='descriptive, 120 archived same-start pairs; first four continuous actions only; clean counterpart is diagnostic',
          clean_only_prior=True, modified_scores=0, Plus_used_for_candidate_selection=False))
    print(summary, flush=True)


if __name__ == '__main__':
    run()
