"""Verify paired visual readout changes on the independent clean split."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import os

import numpy as np

from . import grasp_alignment_readout as experiment
from ..camera_geometry_gate.qualify import read, sha, write


def key(row):
    return row['task'], row['episode'], row['frame'], row['target'], row['class_name']


def pair(rows, candidate, baseline):
    wins, losses = [], []
    task = defaultdict(lambda: {'wins': 0, 'losses': 0, 'frames': 0})
    differences = defaultdict(lambda: defaultdict(list))
    for row in rows:
        label = row['class_name']
        expected = label == 'held'
        p = row['held_probability']
        a = (p[candidate] >= 0.5) == expected
        b = (p[baseline] >= 0.5) == expected
        if a and not b:
            wins.append(key(row))
        if b and not a:
            losses.append(key(row))
        counts = task[row['task']]
        counts['wins'] += int(a and not b)
        counts['losses'] += int(b and not a)
        counts['frames'] += 1
        differences[row['episode']][label].append(int(a) - int(b))
    classes = ('unheld', 'held')
    d = np.array([[np.mean(stats[c]) if stats[c] else np.nan for c in classes]
                  for stats in differences.values()])
    index = np.random.default_rng(experiment.SEED).integers(len(d), size=(4000, len(d)))
    sampled = d[index]
    assert np.isfinite(sampled).any(axis=1).all()
    scores = np.nanmean(sampled, axis=1).mean(axis=1)
    return dict(frame_wins=wins, frame_losses=losses, by_task=task,
                balanced_change=float(np.nanmean(d, axis=0).mean()),
                paired_episode_percentile95=np.quantile(scores, [.025, .975]).tolist())


def run(fit_job, proprio_job):
    here = experiment.HERE
    experiment.checked(experiment.EXECUTION)
    visual_path = here / f'grasp_alignment_readout_CPU_{fit_job}/verified.json'
    proprio_path = here / f'grasp_alignment_proprio_CPU_{proprio_job}/verified.json'
    fit, proprio = read(visual_path), read(proprio_path)
    assert fit['lock'] == proprio['lock'] == sha(experiment.EXECUTION)
    assert fit['train_rows'] == proprio['train_rows'] == 700
    assert fit['validation_rows'] == proprio['validation_rows'] == 153
    assert fit['plus_training_inputs'] == proprio['plus_training_inputs'] == proprio['rgb_inputs'] == 0
    assert sha(visual_path.with_name('heads.json')) == fit['heads_sha']
    for path, digest in fit['input_proofs'].items():
        assert sha(Path(path)) == digest, path
    no_image, image, shuffled = experiment.ARMS
    rows = fit['validation_predictions']
    reference = proprio['predictions']
    assert [key(r) for r in rows] == [key(r) for r in reference]
    a = np.array([r['held_probability'][no_image] for r in rows])
    b = np.array([r['held_probability'] for r in reference])
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-8)
    assert len(fit['training_permutation']) == 700
    assert all(left_ep != right_ep for left_ep, _, _, _, right_ep, _ in fit['training_permutation'])
    comparisons = {baseline: pair(rows, image, baseline) for baseline in (no_image, shuffled)}
    metrics = {arm: fit['metrics'][arm]['validation'] for arm in experiment.ARMS}
    for baseline, effect in comparisons.items():
        expected = metrics[image]['episode_balanced_accuracy'] - metrics[baseline]['episode_balanced_accuracy']
        assert abs(effect['balanced_change'] - expected) < 1e-12
    actual_losses = [dict(key=key(r), probabilities=r['held_probability']) for r in rows
                     if r.get('uninterrupted_close_since')]
    assert len({r['key'][1] for r in actual_losses}) == 1
    folder = here / f'grasp_alignment_readout_review_CPU_{os.environ["SLURM_JOB_ID"]}'
    folder.mkdir()
    write(folder / 'verified.json', dict(sources={str(p): sha(p) for p in (visual_path, proprio_path, Path(__file__))},
                                          max_independent_no_image_probability_delta=float(np.max(abs(a-b))),
                                          metrics=metrics, comparisons=comparisons, actual_contact_losses=actual_losses,
                                          additional_policy_updates=0, new_rollouts=0, plus_training_inputs=0))
    lines = ['# Current visual evidence for detecting target contact', '',
             'The logistic readouts used 700 frames from 308 original clean training episodes. '
             'The pre-existing clean validation split contains 71 episodes, 70 with scored labels. '
             'All three arms evaluate the same 153 frames. This diagnostic generates no new policy actions.', '',
             '| Readout | Held recall | Unheld recall | Episode-balanced accuracy |',
             '| --- | ---: | ---: | ---: |']
    names = ('Current wrist and causal action history', 'Current dual-view DINOv2 plus the same inputs',
             'DINOv2 training images permuted within role')
    for arm, name in zip(experiment.ARMS, names, strict=True):
        m = metrics[arm]
        lines.append(f"| {name} | {m['held']['correct']}/{m['held']['total']} | "
                     f"{m['unheld']['correct']}/{m['unheld']['total']} | {m['episode_balanced_accuracy']:.1%} |")
    lines.extend(['', 'The visual arm compared with each control on the same validation frames. '
                  'Differences use equal class and episode weights. Intervals describe a paired resampling of '
                  'the observed clean episodes.', ''])
    for control in (no_image, shuffled):
        effect = comparisons[control]
        lower, upper = effect['paired_episode_percentile95']
        lines.append(f"- Versus {names[experiment.ARMS.index(control)]}, "
                     f"{len(effect['frame_wins'])} frames corrected and {len(effect['frame_losses'])} regressed. "
                     f"The balanced change was {100*effect['balanced_change']:+.2f} points "
                     f"({100*lower:+.2f} to {100*upper:+.2f}).")
    lines.extend(['', 'The label inventory contains one independent episode of contact loss under continuous '
                  'closure. It gives limited evidence about grip retention. The known demonstration target is '
                  'provided as a role input to every arm. A deployed monitor would need the intended role at runtime.', '',
                  '[Per-frame and per-task evidence](verified.json)'])
    (folder / 'findings.md').write_text('\n'.join(lines) + '\n')
    print(folder / 'findings.md', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('fit_job', type=int)
    parser.add_argument('proprio_job', type=int)
    run(**vars(parser.parse_args()))
