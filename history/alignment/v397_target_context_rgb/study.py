"""Separate target appearance from surrounding background before video encoding."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v250_background_pregrasp_replay import render_and_score as replay
from v261_gallery_same_state import diagnose as history
from v273_wrist_region_action_causality import diagnose as regional
from v325_temporal_background_causality import slots as temporal


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
RESULT = BASE / 'verified.json'
MODES = ('original_background', 'matched_clean', 'target_rgb', 'equal_nearby_context_rgb',
         'all_wrist_context_rgb', 'whole_wrist_rgb', 'whole_external_rgb')


def regions(target):
    target = target.astype(bool)
    assert target.shape == (256, 256)
    if not target.any():
        return {'target_rgb': target, 'equal_nearby_context_rgb': target.copy()}
    others = np.flatnonzero(~target.ravel())
    assert target.sum() <= len(others)
    dist = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ranking = np.argsort(dist.ravel()[others], kind='stable')[:int(target.sum())]
    nearby = np.zeros(target.size, dtype=bool)
    nearby[others[ranking]] = True
    return dict(target_rgb=target, equal_nearby_context_rgb=nearby.reshape(target.shape))


def fixture():
    target = np.zeros((256, 256), dtype=bool)
    target[10:27, 40:63] = True
    rr = regions(target)
    near = rr['equal_nearby_context_rgb']
    assert np.array_equal(rr['target_rgb'], target) and near.sum() == target.sum()
    assert not (near & target).any()
    clean = np.full((256, 256, 3), 167, dtype=np.uint8)
    plus = np.full_like(clean, 23)
    a = np.where(target[..., None], clean, plus)
    b = np.where(~target[..., None], clean, plus)
    assert np.array_equal(np.where(target[..., None], a, b), clean)
    assert not regions(np.zeros_like(target))['equal_nearby_context_rgb'].any()


def freeze():
    fixture()
    assert not PLAN.exists()
    old = temporal.checked()
    proof = read(temporal.BASE / 'verified.json')
    assert proof['plan'] == old['identity_sha256'] and len(old['pairs']) == 40
    closure = BASE.parent / 'reports/native784_coverage_after_camera_and_noise_20261122.json'
    list_cases = read(closure)['remaining_cases']
    common_bg = sorted(set(list_cases) & old['pairs'].keys())
    assert len(common_bg) == 24
    files = (Path(__file__), temporal.PLAN, temporal.BASE / 'verified.json',
             history.OLD_ACTIONS, history.OLD_LOCALIZATION, closure, *sorted(BASE.glob('*.sbatch')))
    p = dict(utc=now(), upstream=old['identity_sha256'], renderer=old['renderer'], checkpoint=old['checkpoint'],
             snapshot=old['snapshot'], pairs=old['pairs'], parts=old['parts'], leads=old['leads'],
             historical_background_failed=common_bg, modes=MODES, training_updates=0, new_scores=0,
             scope='matched physical state diagnostic on exposed background cases only',
             sources={str(f): sha(f) for f in files})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print('RGB_TARGET_CONTEXT_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


def render(part, suite, temp):
    checked()
    with patch.object(temporal, 'BASE', BASE):
        temporal.render(str(part), suite, temp)


def inputs(clean, plus, mask, observation_type):
    def wrapped(wrist):
        return observation_type(plus.image, wrist, plus.proprio, plus.instruction)

    group = regions(mask)
    return dict(original_background=plus, matched_clean=clean,
                target_rgb=wrapped(np.where(group['target_rgb'][..., None], clean.wrist_image, plus.wrist_image)),
                equal_nearby_context_rgb=wrapped(np.where(group['equal_nearby_context_rgb'][..., None],
                                                        clean.wrist_image, plus.wrist_image)),
                all_wrist_context_rgb=wrapped(np.where(mask[..., None], plus.wrist_image, clean.wrist_image)),
                whole_wrist_rgb=wrapped(clean.wrist_image),
                whole_external_rgb=observation_type(clean.image, plus.wrist_image, plus.proprio, plus.instruction))


def measure(rt, p, part, temp, out):
    from wrappers.models import CurrentObservation

    _, _, starts, archive = replay.inputs(p['snapshot'])
    old = read(history.OLD_ACTIONS)['rows']
    old_geometry = read(history.OLD_LOCALIZATION)['rows']
    results, clean_actions = {}, {}
    for case in p['parts'][str(part)]:
        anchor = p['pairs'][case]
        instruction = starts['cases'][case]['actual']['instruction']
        assert instruction == starts['cases'][anchor]['actual']['instruction']
        with (np.load(temp / f'{anchor}.npz', allow_pickle=False) as a,
              np.load(temp / f'{case}.npz', allow_pickle=False) as b):
            for lead in p['leads']:
                key = f'{case}:{lead}'
                rec = old[key]
                geometry = regional.check_pair((a, b), out, anchor, case, lead, rec, p, archive)
                assert geometry == old_geometry[key]['geometry']['wrist_image']
                clean, plus = (CurrentObservation(*(array[f'{lead}_{k}'] for k in ('image', 'wrist', 'pose')),
                                                   instruction) for array in (a, b))
                target = a[f'{lead}_masks'][1].astype(bool)
                assert target.sum() == geometry['mask_pixels'][0]
                conditions = inputs(clean, plus, target, CurrentObservation)
                assert tuple(conditions) == MODES
                actions, differences = {}, {}
                raw = rt.predict_action(plus, rec['seed'])
                np.testing.assert_array_equal(raw, rec['blocks']['ood'])
                if (anchor, lead) not in clean_actions:
                    clean_action = rt.predict_action(clean, rec['seed'])
                    np.testing.assert_array_equal(clean_action, rec['blocks']['clean'])
                    clean_actions[anchor, lead] = clean_action
                for mode, obs in conditions.items():
                    diff = sum(int(np.any(ref != altered, axis=-1).sum())
                               for ref, altered in ((plus.image, obs.image), (plus.wrist_image, obs.wrist_image)))
                    differences[mode] = diff
                    if mode == 'matched_clean':
                        value = clean_actions[anchor, lead]
                    elif not diff:
                        value = raw
                    else:
                        value = rt.predict_action(obs, rec['seed'])
                    actions[mode] = value.tolist()
                results[key] = dict(case=case, lead=lead, task=rec['task'], physics=rec['exact_physics'],
                                    seed=rec['seed'], target_pixels=int(target.sum()),
                                    changed_pixels=differences, actions=actions)
        if len(results) % 10 == 0:
            print('RGB_TARGET_CONTEXT_PAIRS', part, len(results), flush=True)
            write(out / 'progress.json', dict(rows=results, paired_states=len(results)))
    return results


def run(part):
    import torch
    from v259_gallery_attention import probe
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    frozen = temporal.checked()
    assert p['upstream'] == frozen['identity_sha256']
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    gallery = probe.checked()
    point = gallery['source_checkpoint']
    with TemporaryDirectory(dir='/tmp', prefix='researcher_rgb_target_context_') as temp:
        for suite in ('clean', 'plus'):
            subprocess.run([sys.executable, '-B', '-u', '-m', 'v397_target_context_rgb.study',
                            'render', str(part), suite, temp], check=True)
        receipts = {str(f): sha(f) for suite in ('clean', 'plus') for f in (out / suite).glob('*.json')
                    if f.stem in frozen['archive_render']}
        assert len(receipts) == 30
        assert all(frozen['sources'][frozen['archive_render'][Path(f).stem]] == h for f, h in receipts.items())
        rt = regional.restored(out, p, point, gallery)
        stamp = FrozenCheckpointFingerprint()
        expected = stamp(rt.model)
        assert expected == point['fingerprint']
        rt.model.requires_grad_(False)
        with torch.no_grad():
            rows = measure(rt, p, part, Path(temp), out)
        assert len(rows) == 40 and expected == stamp(rt.model)
    assert not Path(temp).exists()
    write(out / 'completed.json', dict(plan=p['identity_sha256'], part=part, rows=rows, receipts=receipts,
                                      new_scores=0, optimizer_updates=0, temporary_images_purged=True))


def audit(jobs):
    p = checked()
    ref = read(history.OLD_ACTIONS)['rows']
    rows = {}
    sources = {}
    for part, job in enumerate(jobs):
        slurm_done(job)
        path = BASE / f'GPU_{job}/completed.json'
        a = read(path)
        assert a['plan'] == p['identity_sha256'] and a['part'] == part and a['temporary_images_purged']
        assert a['new_scores'] == a['optimizer_updates'] == 0 and len(a['receipts']) == 30
        assert all(sha(f) == h for f, h in a['receipts'].items())
        assert set(a['rows']) == {f'{case}:{lead}' for case in p['parts'][str(part)] for lead in p['leads']}
        rows.update(a['rows'])
        sources[str(path)] = sha(path)
    assert len(rows) == 80
    by_lead = {}
    table = []
    for key, val in rows.items():
        check = ref[key]
        assert val['actions']['matched_clean'] == check['blocks']['clean']
        assert val['actions']['original_background'] == check['blocks']['ood'] and val['physics'] == check['exact_physics']
        ref_action = np.asarray(check['blocks']['clean'])
        errors = {}
        for name, cmds in val['actions'].items():
            commands = np.asarray(cmds)
            assert commands.shape == (8, 7) and np.isfinite(commands).all()
            errors[name] = float(np.sqrt(np.mean((commands[:4, :3] - ref_action[:4, :3]) ** 2)))
        table.append(dict(case=val['case'], task=val['task'], lead=val['lead'], target_pixels=val['target_pixels'],
                          historical_hard=val['case'] in p['historical_background_failed'],
                          errors=errors, rgb_pixels_changed=val['changed_pixels']))
    for lead in p['leads']:
        group = [row for row in table if row['lead'] == lead]
        by_lead[str(lead)] = {}
        for label, chosen in (('all', group),
                              ('visible_target', [r for r in group if r['target_pixels']]),
                              ('historical_hard', [r for r in group if r['historical_hard']])):
            by_lead[str(lead)][label] = dict(windows=len(chosen), scores={
                arm: regional.paired(chosen, arm, 'original_background') for arm in MODES},
                foreground_minus_local_context=regional.paired(chosen, 'target_rgb', 'equal_nearby_context_rgb'))
    write(RESULT, dict(utc=now(), plan=p['identity_sha256'], paired_states=80, rows=table,
                       by_lead=by_lead, sources=sources, optimizer_updates=0, new_scores=0))
    print('RGB_TARGET_CONTEXT_AUDITED', by_lead, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest='task', required=True)
    cmds.add_parser('freeze')
    cmds.add_parser('run').add_argument('part', type=int, choices=(0, 1))
    cmds.add_parser('audit').add_argument('jobs', nargs=2)
    rd = cmds.add_parser('render')
    rd.add_argument('part', type=int, choices=(0, 1))
    rd.add_argument('suite', choices=('clean', 'plus'))
    rd.add_argument('temp')
    kwargs = vars(cli.parse_args())
    {'freeze': freeze, 'run': run, 'audit': audit, 'render': render}[kwargs.pop('task')](**kwargs)
