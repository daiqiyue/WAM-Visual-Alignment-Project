"""Limit the clean-fitted background edit to corrected external current tokens."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from v166_clean_object_motion_readout.probe import slurm_done
from v218_proprio_memory_projection.screen import losses
from v259_gallery_attention import probe as source
from v273_wrist_region_action_causality import diagnose as native
from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
from v325_temporal_background_causality.slots import INDICES
from v33.common import allocation, digest, now, sha, write
from v363_shared_noise_flow.sensor_input_audit import observation
from v367_clean_static_background import screen as strict
from v368_clean_robust_background import pipeline as robust
from wrappers.models import CurrentObservation


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
ARCHIVE = BASE.parent / 'v184_query_free_wrist_policy/development'
EXTERNAL = INDICES['current_external']


def correction(current, bank):
    row = bank.get(current.instruction)
    if row is None:
        return current, np.zeros(196, dtype=np.float32)
    image, mask = strict.atlas.project(current.image, *row)
    # Map support to the nominal external camera grid. This does not truncate the VAE receptive field.
    fractions = cv2.resize(mask.astype(np.float32), (14, 14), interpolation=cv2.INTER_AREA).reshape(-1)
    assert np.isfinite(fractions).all() and (fractions >= 0).all() and (fractions <= 1.00001).all()
    fractions = np.minimum(fractions, 1.)
    return (CurrentObservation(image, current.wrist_image, current.proprio, current.instruction), fractions)


def blend(raw, corrected, fractions):
    assert len(raw) == len(corrected) == 8 and fractions.shape == (196,)
    active = fractions > 0
    if not active.any():
        return raw
    indices = torch.as_tensor(EXTERNAL[active], device=raw[0].device)
    weights = torch.as_tensor(fractions[active], device=raw[0].device).view(1, -1, 1)
    output = []
    for native_value, edited_value in zip(raw, corrected, strict=True):
        assert native_value.shape == edited_value.shape == (1, 784, 2048)
        base, replacement = [m.index_select(1, indices).float() for m in (native_value, edited_value)]
        edited = native_value.clone()
        edited.index_copy_(1, indices, torch.lerp(base, replacement, weights).to(edited.dtype))
        output.append(edited)
    return output


def fixture():
    arrays = [torch.zeros(1, 784, 2048, dtype=torch.bfloat16)] * 8
    corrected = [torch.full_like(arrays[0], 4.)] * 8
    weights = np.zeros(196, dtype=np.float32)
    assert blend(arrays, corrected, weights) is arrays
    weights[3], weights[14] = 0.25, 1.0
    edited = blend(arrays, corrected, weights)
    expected = arrays[0].clone()
    expected[:, EXTERNAL[3]], expected[:, EXTERNAL[14]] = 1, 4
    assert all(torch.equal(value, expected) for value in edited)
    assert torch.all(arrays[0] == 0) and torch.all(corrected[0] == 4)
    untouched = np.setdiff1d(np.arange(784), EXTERNAL)
    assert torch.all(edited[0][:, untouched] == 0)


def read(path):
    return strict.atlas.read(path)


def fit_bank():
    with robust.use_robust_atlas():
        parent = strict.checked()
        bank = strict.train_atlas()
    return parent, bank


def freeze():
    torch.set_num_threads(1)
    fixture()
    parent, _ = fit_bank()
    screen = read(robust.BASE / 'verified_action_screen.json')
    assert screen['eligible_for_development'] and screen['clean_windows'] == 142
    shards = sorted(ARCHIVE.glob('verified_shard*.json'))
    all_rows = [r for f in shards for r in read(f)['rows']]
    assert len(all_rows) == len({r['case_id'] for r in all_rows}) == 140
    baseline = [r for r in all_rows if r['suite'] == 'clean']
    backgrounds = [r for r in all_rows if r['category'] == 'Background Textures']
    assert len(baseline) == 20 and len(backgrounds) == 40
    assert all(r['checkpoint_sha256'] == parent['checkpoint'] for r in baseline + backgrounds)
    paths = [Path(__file__), BASE / 'GPU.sbatch', robust.PLAN, robust.ATLAS,
             robust.BASE / 'verified_action_screen.json', source.PLAN, Path(native.__file__), *shards]
    plan = dict(utc=now(), checkpoint=parent['checkpoint'], validation=parent['validation'],
                clean=baseline, background=backgrounds, optimizer_updates=0, new_rollouts=0,
                only_clean_for_any_fit=True, screen_before_background_diagnosis=True,
                maximum_clean_error_ratio=1.03, positions=EXTERNAL.tolist(),
                rule='replace only native external current memory, at measured corrected pixel coverage per grid cell',
                sources={str(f): sha(f) for f in paths})
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['optimizer_updates'] == p['new_rollouts'] == 0 and p['only_clean_for_any_fit']
    assert EXTERNAL.tolist() == p['positions'] and all(sha(f) == h for f, h in p['sources'].items())
    return p


def phased(rt, current, seed, bank):
    edited, alpha = correction(current, bank)
    before_cpu, before_cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
    primary = native.memory(rt, current, seed)
    raw = native.action(rt, current, seed, primary)
    if alpha.any():
        second = native.memory(rt, edited, seed)
        modified = native.action(rt, current, seed, blend(primary, second, alpha))
        rendered = native.action(rt, edited, seed, second)
    else:
        modified = rendered = raw
    assert torch.equal(before_cpu, torch.get_rng_state()) and torch.equal(before_cuda, torch.cuda.get_rng_state())
    return {'native': raw, 'local': modified, 'full': rendered}, int((alpha > 0).sum())


def archived(row):
    values = observation(row)
    path = Path(row['metadata']).with_name('actions.npy')
    assert sha(path) == row['executed_action_array_sha256']
    command = np.load(path, allow_pickle=False)[:8].copy()
    command[:, 6] = command[:, 6] < 0
    current = CurrentObservation(*(values[k] for k in ('external', 'wrist', 'proprio', 'instruction')))
    return current, command, values['state']


def episode_metrics(rows):
    samples = defaultdict(list)
    for row in rows:
        samples[row['episode']].append([row['losses'][k] for k in ('native', 'local', 'full')])
    matrix = np.array([np.mean(rs, axis=0) for rs in samples.values()])
    assert matrix.shape == (71, 3, 2) and np.isfinite(matrix).all()
    return matrix.mean(axis=0)


@torch.no_grad()
def run():
    from v6.data import Windows

    node = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    plan, spec = checked(), source.checked()
    _, bank = fit_bank()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = native.restored(out, plan, spec['source_checkpoint'], spec)
    digest_model = FrozenCheckpointFingerprint()
    frozen = digest_model(rt.model)
    assert frozen == spec['source_checkpoint']['fingerprint']
    rt.model.eval().requires_grad_(False)
    demo = Windows('validation')
    rows = []
    for index in plan['validation']:
        item = demo.get(index)
        assert item['split'] == 'validation'
        actions, n = phased(rt, item['current'], 168000+index, bank)
        scores = {k: losses(rt, v, item) for k, v in actions.items()}
        rows.append(dict(index=index, episode=item['episode_index'], edited_cells=n, losses=scores))
        if len(rows) % 20 == 0:
            print('REAL_LOCAL_CLEAN_WINDOWS', len(rows), flush=True)
    scores = episode_metrics(rows)
    ratios = scores[1] / scores[0]
    eligible = bool((ratios <= plan['maximum_clean_error_ratio']).all())
    clean_path = out / 'clean.json'
    write(clean_path, dict(plan=plan['identity_sha256'], node=node['NodeList'], eligible=eligible,
                            ratios=ratios.tolist(), average=scores.tolist(), rows=rows))
    references = {}
    for row in plan['clean']:
        c, commands, state = archived(row)
        actions, _ = phased(rt, c, row['policy_seed'], bank)
        np.testing.assert_array_equal(actions['native'], commands)
        references[row['task_index'], row['init_state_id']] = commands, state
    background = []
    for row in plan['background']:
        c, raw, state = archived(row)
        ref, paired_state = references[row['task_index'], row['init_state_id']]
        np.testing.assert_array_equal(state, paired_state)
        actions, n = phased(rt, c, row['policy_seed'], bank)
        np.testing.assert_array_equal(actions['native'], raw)
        errors = {k: float(np.sqrt(np.mean((a[:, :3].astype(np.float64)-ref[:, :3])**2))) for k, a in actions.items()}
        background.append(dict(case_id=row['case_id'], task=row['task_index'], edited_cells=n,
                               xyz_rms=errors, raw_exact=True))
    assert digest_model(rt.model) == frozen
    write(out / 'completed.json', dict(plan=plan['identity_sha256'], clean_sha256=sha(clean_path),
                                      original_policy_unchanged=True, archived_no_training=True,
                                      background=background))


def audit(job):
    slurm_done(job)
    p = checked()
    root = BASE / f'GPU_{job}'
    clean, all_rows = (read(root / f) for f in ('clean.json', 'completed.json'))
    assert clean['plan'] == all_rows['plan'] == p['identity_sha256']
    assert sha(root / 'clean.json') == all_rows['clean_sha256'] and all_rows['original_policy_unchanged']
    assert [x['index'] for x in clean['rows']] == p['validation'] and len(clean['rows']) == 142
    rows = all_rows['background']
    assert [r['case_id'] for r in rows] == [r['case_id'] for r in p['background']]
    assert len(rows) == 40 and all(r['raw_exact'] for r in rows)
    result = dict(utc=now(), job=job, plan=p['identity_sha256'], clean_eligible=clean['eligible'],
                  clean_ratios=clean['ratios'], scope='first action block only, no additional rollout',
                  background={k: dict(median_xyz_rms=float(np.median([r['xyz_rms'][k] for r in rows])),
                                      improved_against_raw=sum(r['xyz_rms'][k] < r['xyz_rms']['native'] for r in rows))
                              for k in ('native', 'local', 'full')},
                  clean_sha256=all_rows['clean_sha256'], result_sha256=sha(root/'completed.json'))
    assert not (BASE / 'verified.json').exists()
    write(BASE / 'verified.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'run', 'audit'))
    parser.add_argument('job', nargs='?')
    args = parser.parse_args()
    if args.stage == 'audit':
        audit(args.job)
    else:
        {'freeze': freeze, 'run': run}[args.stage]()
