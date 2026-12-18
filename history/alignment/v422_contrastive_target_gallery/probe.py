"""Test clean-only distractor prototypes using a frozen visual encoder."""

from argparse import ArgumentParser
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v250_background_pregrasp_replay import registered_score, render_and_score
from v257_clean_target_gallery import screen as gallery
from v321_grasp_background_transfer import transfer as paired_states


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
BANK = BASE / 'gallery.npz'
CLEAN = ROOT / 'dataset_split_v3.json'
ENCODER = gallery.source.DINO
K_PATCHES = 8
PENALTIES = (.25, .5, 1.)
ARMS = ('target_only', 'hard_distractors', 'spaced_distractors')
read = gallery.read


def normalized_text(text):
    return ' '.join(text.lower().split())


def clean_rows():
    original, extraction = gallery.source.checked()
    receipt = read(gallery.ARCHIVE / 'completed.json')
    assert receipt['plan'] == extraction['identity_sha256'] and receipt['frozen_dino_verified']
    assert all(sha(f) == receipt['sources'][str(f)] for f in gallery.FEATURES.values())
    rows = [gallery.load(original, name, source) for name, source in gallery.FEATURES.items()]
    assert len(rows[0]['rows']) == 321 and len(set(rows[0]['episode'])) == 148
    assert len(rows[1]['rows']) == 47 and len(set(rows[1]['episode'])) == 24
    assert set(rows[0]['episode']).isdisjoint(rows[1]['episode'])
    return rows


def prototypes(features, support):
    """Use observed off-target tokens at least one grid cell from target support."""
    assert len(support) and np.all((np.asarray(support) >= 0) & (np.asarray(support) < 196))
    features = gallery.unit(features)
    target = gallery.unit(features[support].mean(axis=0))
    sep = abs(gallery.GRID[:, None] - gallery.GRID[np.asarray(support)][None]).max(axis=2).min(axis=1)
    outside = np.flatnonzero(sep > 1.01 / 14)
    if len(outside) < K_PATCHES:
        # Broad target windows can still contribute a positive prototype.
        return target, np.zeros((2, K_PATCHES, features.shape[-1]), dtype=features.dtype), False
    top = outside[np.argsort(-(features[outside] @ target), kind='stable')[:K_PATCHES]]
    spaced = outside[np.linspace(0, len(outside) - 1, K_PATCHES, dtype=int)]
    return target, np.stack([features[top], features[spaced]]), True


def score(state, tokens, bank, keep=None):
    """Only task, pose, time and wrist RGB enter this query."""
    if keep is None:
        keep = slice(None)
    positive, selected = gallery.retrieve(state, tokens, bank['states'][keep], bank['positive'][keep], bank['episodes'][keep])
    options = bank['negative'][keep][selected]
    active = bank['active'][keep][selected]
    penalties = np.einsum('pd,evkd->evpk', gallery.unit(tokens), options).max(axis=-1).clip(min=0)
    penalties = (penalties * active[:, None, None]).mean(axis=0)
    return positive, penalties, bank['episodes'][keep][selected]


def has_template(state, bank, selector=slice(None)):
    return bool(np.any(bank['states'][selector, :10].argmax(axis=1) == state[:10].argmax()))


def choose_maps(positive, negative, weight):
    return [positive, *(positive[None] - weight * negative)]


def observation_scores(state, tokens, bank, weight):
    if not has_template(state, bank):
        return {}, []
    positive, negative, neighbors = score(state, tokens, bank)
    maps = choose_maps(positive, negative, weight)
    peaks = {name: int(vector.argmax()) for name, vector in zip(ARMS, maps, strict=True)}
    return peaks, neighbors.tolist()


def summarize(rows, group):
    units = sorted(set(row[group] for row in rows))
    values = np.asarray([[np.mean([r['error_px'][a] for r in rows if r[group] == unit]) for a in ARMS] for unit in units])
    assert len(units) > 0 and np.isfinite(values).all()
    draws = np.random.default_rng(422).integers(len(units), size=(3000, len(units)))
    interval = np.quantile((values[:, 1] - values[:, 0])[draws].mean(axis=1), [.025, .975])
    return dict(windows=len(rows), independent_units=len(units), error_px=dict(zip(ARMS, values.mean(axis=0).tolist(), strict=True)),
                contrast_minus_target_interval_px=interval.tolist())


def freeze():
    previous = paired_states.checked()
    state_probe = read(paired_states.BASE / 'verified.json')
    assert state_probe['plan'] == previous['identity_sha256'] and state_probe['pairs'] == 40
    assert state_probe['clean_only_fit'] and state_probe['new_rollouts'] == state_probe['new_policy_updates'] == 0
    assert len(set(previous['pairs'].values())) == 20 and previous['lead'] == 16
    fit, held = clean_rows()
    source_candidates = [Path(__file__), *BASE.glob('*.sbatch'), gallery.PLAN, gallery.BASE / 'verified.json', gallery.source.measure.PLAN, CLEAN,
                         paired_states.PLAN, paired_states.BASE / 'verified.json', ENCODER / 'model.safetensors', ENCODER / 'config.json',
                         gallery.ARCHIVE / 'completed.json', *gallery.FEATURES.values(),
                         *(paired_states.BASE / f'GPU_{job}/completed.json' for job in (7231774, 7231775))]
    plan = dict(utc=now(), fit_windows=len(fit['rows']), held_windows=len(held['rows']), pairs=previous['pairs'], lead=previous['lead'],
                input='task/pose/current image and elapsed step; no target or future info in queries', arms=ARMS,
                fixed_distractor_count=K_PATCHES, candidate_penalties=PENALTIES, held_clean_original_only=True,
                initialize_from_clean_demonstration_features=True, plus_used_for_fit=0, policy_updates=0, scored_rollouts=0,
                sources={str(f): sha(f) for f in source_candidates})
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('DISTRACTOR_GALLERY_LOCKED', plan['identity_sha256'], flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(p) == h for p, h in plan['sources'].items())
    return plan


def fit():
    plan = checked()
    clean, held = clean_rows()
    old_control = read(gallery.BASE / 'verified.json')
    target, negative, active = [], [], []
    for row, vectors in zip(clean['rows'], clean['visual'], strict=True):
        assert row['window']['split'] == 'train'
        pos, neg, okay = prototypes(vectors, row['views']['wrist_image']['target']['support'])
        target.append(pos)
        negative.append(neg)
        active.append(okay)
    bank = dict(states=clean['states'], positive=np.stack(target), negative=np.stack(negative),
                active=np.asarray(active), episodes=clean['episode'])
    folds = np.searchsorted(np.unique(clean['episode']), clean['episode']) % 5
    loss, evaluation_episodes = [], []
    for i, (state, tokens, coord) in enumerate(zip(clean['states'], clean['visual'], clean['coords'], strict=True)):
        keep = folds != folds[i]
        if not has_template(state, bank, keep):
            continue
        pos, penalty, used = score(state, tokens, bank, keep)
        assert clean['episode'][i] not in used
        peaks = [int((pos - w * penalty[0]).argmax()) for w in (0., *PENALTIES)]
        loss.append(256 * np.linalg.norm(gallery.GRID[peaks] - coord, axis=-1))
        evaluation_episodes.append(clean['episode'][i])
    evaluation_episodes = np.asarray(evaluation_episodes)
    ep_means = [np.asarray(loss)[evaluation_episodes == ep].mean(axis=0) for ep in np.unique(evaluation_episodes)]
    means = np.mean(ep_means, axis=0)
    weight = PENALTIES[np.argmin(means[1:])]
    held_rows = []
    for state, tokens, coord, row, old in zip(held['states'], held['visual'], held['coords'], held['rows'], old_control['rows'], strict=True):
        assert row['window'] == old['window'] and row['window']['split'] == 'validation'
        peaks, neighbors = observation_scores(state, tokens, bank, weight)
        assert peaks['target_only'] == old['location']['gallery_only']
        error = {name: float(256 * np.linalg.norm(gallery.GRID[peak] - coord)) for name, peak in peaks.items()}
        held_rows.append(dict(episode=row['window']['episode_index'], window=row['window'], error_px=error, neighbors=neighbors, peaks=peaks))
    assert not BANK.exists()
    np.savez_compressed(BANK, **bank)
    result = dict(plan=plan['identity_sha256'], source_bank_sha256=sha(BANK), weight=weight,
                  cv_train_mean_px=dict(zip(map(str, (0., *PENALTIES)), means.tolist())), bank_active=int(sum(active)),
                  cv_windows_with_templates=len(loss), covered_tasks=np.unique(bank['states'][:, :10].argmax(axis=1)).tolist(),
                  fit_episodes=len(set(clean['episode'])), held=summarize(held_rows, 'episode'), held_rows=held_rows,
                  plus_used_for_fit=0, policy_updates=0, scored_rollouts=0)
    write(BASE / 'verified_clean.json', result)
    print('DISTRACTOR_GALLERY_CLEAN', result['held'], 'penalty', weight, flush=True)


def run(suite):
    import torch
    from transformers import Dinov2WithRegistersModel
    from wrappers.models import CurrentObservation

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    plan = checked()
    fit_report = read(BASE / 'verified_clean.json')
    assert fit_report['plan'] == plan['identity_sha256'] and fit_report['source_bank_sha256'] == sha(BANK)
    assert fit_report['plus_used_for_fit'] == 0
    with np.load(BANK, allow_pickle=False) as data:
        bank = dict(data)
    original = render_and_score.inputs(paired_states.SNAPSHOT_JOB)
    _, fixed, proto, _ = original
    assert plan['pairs'] == fixed['matched_pairs']
    cases = fixed['episodes'] if suite == 'clean' else fixed['matched_pairs']
    old = paired_states.checked()
    previous_job = 7231774 if suite == 'clean' else 7231775
    prior = read(paired_states.BASE / f'GPU_{previous_job}/completed.json')
    assert prior['plan'] == old['identity_sha256'] and set(prior['rows']) == set(cases)
    tasks = {normalized_text(row['instruction']): row['task_index'] for row in read(CLEAN)['episodes']}
    assert len(tasks) == 10
    model, info = Dinov2WithRegistersModel.from_pretrained(str(ENCODER), local_files_only=True, output_loading_info=True)
    assert not any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
    model = model.eval().requires_grad_(False).cuda()
    versions = [p._version for p in model.parameters()]
    projection = torch.randn((768, 64), generator=torch.Generator().manual_seed(24601)).cuda() / 8
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rows = []
    with TemporaryDirectory(dir='/tmp', prefix='researcher_distractor_gallery_') as tmp:
        with patch.multiple(render_and_score, BASE=BASE, inputs=lambda _: original):
            render_and_score.render(paired_states.SNAPSHOT_JOB, suite, tmp)
        for case in cases:
            report = read(out / suite / f'{case}.json')
            assert report == read(old['old_frame_reports'][case]) and report['start_exact']
            expected = prior['rows'][case]
            lead = plan['lead']
            stamp = report['frames'][str(lead)]
            assert stamp == expected['stamp']
            instruction = proto['cases'][case]['actual']['instruction']
            with np.load(Path(tmp) / f'{case}.npz', allow_pickle=False) as data:
                registered_score.check_arrays(data, lead, stamp)
                query = CurrentObservation(data[f'{lead}_image'], data[f'{lead}_wrist'], data[f'{lead}_pose'], instruction)
            state = np.r_[np.eye(10)[tasks[normalized_text(instruction)]], query.proprio, stamp['frame'] / 520]
            with torch.no_grad():
                visual = gallery.source.teacher_grid(model, query, projection)[1].cpu().numpy().astype(np.float16).astype(np.float32)
            peaks, neighbors = observation_scores(state, visual, bank, fit_report['weight'])
            # The wrist point and silhouette are read only after the predictor has run.
            label = expected['views']['robot0_eye_in_hand']
            visible = label['center']['in_frame'] and label['mask_pixels'] > 0
            coord = np.asarray(label['center']['pixel_128']) / 128 if visible else None
            error = {name: float(256 * np.linalg.norm(gallery.GRID[peak] - coord)) for name, peak in peaks.items()} if visible else {}
            rows.append(dict(case=case, clean=expected['clean'], stamp=stamp, wrist_camera=label['camera'],
                             visible=visible, peaks=peaks, error_px=error, neighbors=neighbors, task=tasks[normalized_text(instruction)]))
            print('DISTRACTOR_GALLERY_MEASURED', suite, case, visible, bool(peaks), flush=True)
    assert versions == [p._version for p in model.parameters()]
    write(out / 'completed.json', dict(plan=plan['identity_sha256'], suite=suite, rows=rows,
                                       fit_sha256=sha(BASE / 'verified_clean.json'), policy_updates=0, scored_rollouts=0))


def audit(clean_job, plus_job):
    plan = checked()
    sources = [BASE / f'GPU_{job}/completed.json' for job in (clean_job, plus_job)]
    for job in (clean_job, plus_job):
        slurm_done(job)
    clean, plus = map(read, sources)
    assert clean['suite'] == 'clean' and plus['suite'] == 'plus'
    assert all(d['plan'] == plan['identity_sha256'] and d['policy_updates'] == d['scored_rollouts'] == 0 for d in (clean, plus))
    assert all(d['fit_sha256'] == sha(BASE / 'verified_clean.json') for d in (clean, plus))
    anchor = {row['case']: row for row in clean['rows']}
    assert set(anchor) == set(plan['pairs'].values()) and {r['case'] for r in plus['rows']} == plan['pairs'].keys()
    paired = []
    for row in plus['rows']:
        ref = anchor[plan['pairs'][row['case']]]
        assert (row['clean'], row['task'], row['neighbors'], row['wrist_camera']) == (ref['case'], ref['task'], ref['neighbors'], ref['wrist_camera'])
        assert all(row['stamp'][k] == ref['stamp'][k] for k in ('frame', 'exact_physics_hash', 'proprio'))
        if row['visible'] and ref['visible'] and row['peaks'] and ref['peaks']:
            paired.append(dict(plus=row, clean=ref))
    result = dict(utc=now(), plan=plan['identity_sha256'], paired_visible=len(paired), total_pairs=40,
                  plus_cases_without_templates=[r['case'] for r in plus['rows'] if not r['peaks']],
                  plus=summarize([p['plus'] for p in paired], 'clean'), clean=summarize([p['clean'] for p in paired], 'clean'),
                  rows=paired, sources={str(path): sha(path) for path in sources}, no_train_or_new_policy_rollouts=True)
    write(BASE / 'verified_transfer.json', result)
    print('DISTRACTOR_GALLERY_TRANSFER', result['clean'], result['plus'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    stages.add_parser('freeze')
    stages.add_parser('fit')
    stages.add_parser('run').add_argument('suite', choices=('clean', 'plus'))
    audit_args = stages.add_parser('audit')
    audit_args.add_argument('clean_job')
    audit_args.add_argument('plus_job')
    args = vars(parser.parse_args())
    {'freeze': freeze, 'fit': fit, 'run': run, 'audit': audit}[args.pop('stage')](**args)
