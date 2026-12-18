"""Check whether the fixed DINOv3 clean-support cutoff transfers to other observations."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT as WORKSPACE, allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v332_spatial_teacher_transfer.probe import DINO3, read
from v440_clean_patch_memory_retrieval import probe as prior, retrieval


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
CONTRAST = ROOT.parent / 'v441_retrieval_control_contrast/completed.json'
ROUTING = ROOT.parent / 'v398_texture_rank_routing/archived_routing_readback.json'
BASELINE = ROOT.parent / 'v184_query_free_wrist_policy/development/summary.json'
CATEGORY_COUNTS = {'Clean': 20, 'Light Conditions': 40, 'Background Textures': 40, 'Sensor Noise': 40}


def freeze():
    p = read(prior.PLAN)
    study, route, split = read(CONTRAST), read(ROUTING), read(prior.SPLIT)
    assert study['updates'] == study['plus_fit_inputs'] == study['scored_rollouts'] == 0
    train, old_clean = (p['roster'][k] for k in ('train', 'validation'))
    contrast_plan = read(CONTRAST.with_name('plan.json'))
    calibration_ids = {k['calibration'] for k in contrast_plan['clean_episode_partition'].values()}
    calibration = [r for r in old_clean if r['episode'] in calibration_ids]
    excluded = {r['episode'] for r in train + old_clean}
    remaining = []
    for r in split['episodes']:
        if r['split'] == 'validation' and r['episode_index'] not in excluded:
            for fraction in (.25, .75):
                remaining.append(dict(episode=r['episode_index'], frame=int((r['length'] - 8) * fraction),
                                      task=r['task_index'], split='validation'))
    assert len(train) == 60 and len(calibration) == 10 and len(remaining) == 102
    files = (Path(__file__), Path(prior.__file__), Path(retrieval.__file__), prior.PLAN, prior.SPLIT,
             CONTRAST, CONTRAST.with_name('plan.json'), ROUTING, BASELINE, DINO3/'config.json',
             DINO3/'model.safetensors', ROOT/'GPU.sbatch', ROOT/'CPU.sbatch')
    sources = {str(f): sha(f) for f in files}
    for record in train + calibration + remaining:
        prefix = WORKSPACE / 'phase1/assets' / split['repo_id']
        episode = record['episode']
        for directory, suffix in (('data/chunk-000', 'parquet'),
                                  ('videos/chunk-000/observation.images.image', 'mp4'),
                                  ('videos/chunk-000/observation.images.wrist_image', 'mp4')):
            path = str(prefix / directory / f'episode_{episode:06}.{suffix}')
            if path not in sources:
                sources[path] = p['sources'][path] if path in p['sources'] else sha(path)
    archive = {q['case']: q['identical_first_observation_sha256'] for q in route['rows']}
    starts = []
    for row in read(BASELINE)['rows']:
        if row['arm'] != 'query_free_wrist_alignment':
            continue
        case = row['case_id']
        meta = Path(row['metadata'])
        raw = meta.with_name('first_current_before_guard.npz')
        assert sha(raw) == archive[case] and sha(meta) == row['metadata_sha256']
        sources.update({str(raw): archive[case], str(meta): row['metadata_sha256']})
        starts.append(dict(case=case, task=row['task_index'], category=row['category'], observation=str(raw)))
    assert Counter(r['category'] for r in starts) == CATEGORY_COUNTS and len(archive) == len(starts) == 140
    assert {r['case'] for r in starts} == set(archive)
    expected = {str(r['episode']): r['similarity'] for r in study['rows']['clean_calibration']}
    lock = dict(sources=sources, train=train, calibration=calibration, cold_clean=remaining, starts=starts,
                cutoff=study['cutoff'], calibration_expected=expected, inference_only=True,
                scope='Clean demonstrations use fixed quarter and three-quarter frames; archived rollouts only use the saved start observation.',
                scores='unfamiliar iff median matched patch similarity strictly below v441 cutoff. No threshold search.',
                updates=0, new_rollouts=0, plus_fit_inputs=0, formal_holdout=False)
    lock['identity_sha256'] = digest(lock)
    assert not PLAN.exists()
    write(PLAN, lock)
    print('CLEAN_FAMILIARITY_TRANSFER_LOCKED', lock['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == h for path, h in p['sources'].items())
    return p


def score(obs, task, bank, encode):
    query = encode(obs)
    _, matched = retrieval.select(query, bank[task])
    result = float(matched.median())
    assert np.isfinite(result) and -1.001 <= result <= 1.001
    return result


def run():
    import torch
    from v6.data import Windows
    from wrappers.models import CurrentObservation

    allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    assert 'H100' in torch.cuda.get_device_name().upper()
    p = checked()
    encode = retrieval.encoder(DINO3)
    train, held = Windows('train'), Windows('validation')
    bank = {}
    for task in range(10):
        encoded = [encode(prior.observation(train, r)[0]) for r in p['train'] if r['task'] == task]
        assert len(encoded) == 6
        bank[task] = torch.stack(encoded)
    calibration = {}
    for r in p['calibration']:
        key = str(r['episode'])
        calibration[key] = score(prior.observation(held, r)[0], r['task'], bank, encode)
        assert abs(calibration[key] - p['calibration_expected'][key]) < 1e-6
    clean = []
    for r in p['cold_clean']:
        clean.append(dict(**r, similarity=score(prior.observation(held, r)[0], r['task'], bank, encode)))
    print('CLEAN_INDEPENDENT_FAMILIARITY', len(clean), flush=True)
    rollout = []
    for r in p['starts']:
        with np.load(r['observation'], allow_pickle=False) as packet:
            obs = CurrentObservation(packet['image'], packet['wrist_image'], packet['proprio'],
                                     str(packet['instruction'].item()))
        rollout.append(dict(**r, similarity=score(obs, r['task'], bank, encode)))
    output = ROOT / f"GPU_{os.environ['SLURM_JOB_ID']}.json"
    assert not output.exists()
    write(output, dict(plan=p['identity_sha256'], clean=clean, starts=rollout, calibration=calibration,
                       new_rollouts=0, updates=0, plus_fit_inputs=0))


def summarize(rows, cutoff, group_key):
    scores = np.asarray([r['similarity'] for r in rows])
    flagged = [r for r in rows if r['similarity'] < cutoff]
    return dict(rows=len(rows), flagged=len(flagged), unique_groups=len({r[group_key] for r in rows}),
                groups_flagged=len({r[group_key] for r in flagged}), score_range=np.quantile(scores, (0, .5, 1)).tolist(),
                task_flagged=Counter(r['task'] for r in flagged))


def audit(job):
    slurm_done(job)
    p = checked()
    file = ROOT / f'GPU_{job}.json'
    out = read(file)
    assert out['plan'] == p['identity_sha256'] and out['new_rollouts'] == out['updates'] == out['plus_fit_inputs'] == 0
    for key in ('cold_clean', 'starts'):
        actual = out['clean' if key == 'cold_clean' else key]
        assert [{k: v for k, v in row.items() if k != 'similarity'} for row in actual] == p[key]
    assert out['calibration'].keys() == p['calibration_expected'].keys()
    assert all(abs(value - p['calibration_expected'][k]) < 1e-6 for k, value in out['calibration'].items())
    cutoff = p['cutoff']
    stats = {'clean_demo': summarize(out['clean'], cutoff, 'episode')}
    for cat in CATEGORY_COUNTS:
        stats[cat] = summarize([r for r in out['starts'] if r['category'] == cat], cutoff, 'case')
    dst = ROOT / 'verified.json'
    assert not dst.exists()
    write(dst, dict(plan=p['identity_sha256'], source=str(file), source_sha256=sha(file), cutoff=cutoff,
                    audit=stats, scored_rollouts=0, updates=0, plus_fit_inputs=0))
    print('CLEAN_FAMILIARITY_TRANSFER_VERIFIED', stats, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    action = cli.add_subparsers(dest='stage', required=True)
    action.add_parser('freeze')
    action.add_parser('run')
    action.add_parser('audit').add_argument('job')
    args = vars(cli.parse_args())
    {'freeze': freeze, 'run': run, 'audit': audit}[args.pop('stage')](**args)
