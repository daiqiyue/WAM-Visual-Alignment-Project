"""Separate tabletop and other scene pixels in the frozen wrist RGB assay."""

from argparse import ArgumentParser
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v397_target_context_rgb import study as reference


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
SURFACES = ('table', 'enclosure', 'rest')
CONTROLS = ('original_background', 'matched_clean', 'all_wrist_context_rgb')
OLD_JOBS = ('7242695', '7242696')
read = reference.read


def masks_from_geom(seg, geom_type, names):
    table = [i for i, name in enumerate(names) if name and re.fullmatch(r'table_(visual|leg\d+_visual)', name)]
    enclosure = [i for i, name in enumerate(names) if name and
                 (name == 'floor' or re.fullmatch(r'wall_.*_visual', name))]
    geom = seg[..., 0] == geom_type
    return np.stack([geom & np.isin(seg[..., 1], group) for group in (table, enclosure)])


def partition(target, clean, plus):
    assert clean.shape == plus.shape == (2, *target.shape)
    table, enclosure = clean & plus & ~target
    rest = ~target & ~table & ~enclosure
    assert np.array_equal(table.astype(np.uint8) + enclosure + rest, ~target)
    return dict(zip(SURFACES, (table, enclosure, rest), strict=True))


def fixture():
    seg = np.array([[[5, 0], [5, 1], [5, 2]], [[5, 3], [9, 2], [5, 4]]])
    geom = masks_from_geom(seg, 5, ('table_visual', 'table_leg1_visual', 'floor', 'other', None))
    target = np.array([[False, False, True], [False, False, False]])
    parts = partition(target, geom, geom.copy())
    assert [int(parts[x].sum()) for x in SURFACES] == [2, 0, 3]
    missing = geom.copy()
    missing[0, 0, 0] = False
    assert int(partition(target, geom, missing)['table'].sum()) == 1


def freeze():
    fixture()
    old = reference.checked()
    proof = read(reference.RESULT)
    assert proof['plan'] == old['identity_sha256'] and proof['paired_states'] == 80
    assert len(old['historical_background_failed']) == 24
    runs = [reference.BASE / f'GPU_{job}/completed.json' for job in OLD_JOBS]
    assert all(proof['sources'][str(p)] == sha(p) for p in runs)
    paths = [Path(__file__), *BASE.glob('*.sbatch'), reference.PLAN, reference.RESULT, *runs]
    p = dict(utc=now(), original=old['identity_sha256'], prior_runs=[str(path) for path in runs],
             surfaces=list(SURFACES), controls=list(CONTROLS), primary='first four XYZ command RMS to matched clean',
             diagnosis_scope='partition the wrist non-target complement using simulator geometry in both matched renderings',
             cases=old['parts'], leads=old['leads'], optimizer_updates=0, scored_rollouts=0,
             sources={str(path): sha(path) for path in sorted(paths)})
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)
    print('WRIST_SCENE_PARTITION_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(k) == v for k, v in p['sources'].items())
    assert p['original'] == reference.checked()['identity_sha256']
    return p


def render(part, suite, temporary):
    replay = reference.replay
    observe, save = replay.target_observation, replay.write
    captures = []

    def capture(env, obs, selected, instruction):
        from mujoco import mjtObj

        render_camera = env.sim.render
        wrist = list(replay.starts.geometry.CAMERAS.values())[1]

        def capture_render(**kwargs):
            result = render_camera(**kwargs)
            if kwargs.get('camera_name') == wrist and kwargs.get('segmentation'):
                captures.append(masks_from_geom(result[::-1, ::-1], int(mjtObj.mjOBJ_GEOM), env.sim.model.geom_names))
            return result

        with patch.object(env.sim, 'render', side_effect=capture_render):
            return observe(env, obs, selected, instruction)

    def receipt(path, report):
        assert len(captures) == len(report['frames']) + 1 and path.stem == report['case']
        data = {str(lead): mask for lead, mask in zip(report['frames'], captures[1:], strict=True)}
        np.savez_compressed(Path(temporary) / f"{report['case']}_surfaces.npz", **data)
        captures.clear()
        save(path, report)

    with patch.multiple(replay, target_observation=capture, write=receipt), patch.object(reference, 'BASE', BASE):
        reference.render(part, suite, temporary)
    assert not captures


def measure(runtime, old, prior, part, scratch, out):
    from wrappers.models import CurrentObservation

    _, _, starts, archive = reference.replay.inputs(old['snapshot'])
    archived = read(reference.history.OLD_ACTIONS)['rows']
    frozen = prior['rows']
    rows = {}
    for case in old['parts'][str(part)]:
        anchor = old['pairs'][case]
        instruction = starts['cases'][case]['actual']['instruction']
        assert instruction == starts['cases'][anchor]['actual']['instruction']
        with (np.load(scratch / f'{anchor}.npz', allow_pickle=False) as clean_data,
              np.load(scratch / f'{case}.npz', allow_pickle=False) as plus_data,
              np.load(scratch / f'{anchor}_surfaces.npz', allow_pickle=False) as clean_masks,
              np.load(scratch / f'{case}_surfaces.npz', allow_pickle=False) as plus_masks):
            for lead in old['leads']:
                key = f'{case}:{lead}'
                rec = archived[key]
                reference.regional.check_pair((clean_data, plus_data), out, anchor, case, lead, rec, old, archive)
                clean, plus = (CurrentObservation(*(src[f'{lead}_{k}'] for k in ('image', 'wrist', 'pose')), instruction)
                               for src in (clean_data, plus_data))
                target = clean_data[f'{lead}_masks'][1].astype(bool)
                parts = partition(target, clean_masks[str(lead)], plus_masks[str(lead)])
                edits = dict(parts, all_wrist_context_rgb=~target)
                conditions = {name: CurrentObservation(plus.image, np.where(mask[..., None], clean.wrist_image,
                                                                            plus.wrist_image), plus.proprio, instruction)
                              for name, mask in edits.items()}
                actions = {name: runtime.predict_action(obs, rec['seed']).tolist() for name, obs in
                           dict(original_background=plus, matched_clean=clean, **conditions).items()}
                assert all(actions[name] == frozen[key]['actions'][name] for name in CONTROLS), key
                changed = {name: int(np.any(obs.wrist_image != plus.wrist_image, axis=-1).sum())
                           for name, obs in conditions.items()}
                assert sum(changed[name] for name in SURFACES) == changed['all_wrist_context_rgb']
                assert changed['all_wrist_context_rgb'] == frozen[key]['changed_pixels']['all_wrist_context_rgb']
                rows[key] = dict(case=case, task=rec['task'], lead=lead, seed=rec['seed'], physics=rec['exact_physics'],
                                 target_pixels=int(target.sum()), changed_pixels=changed, actions=actions,
                                 mask_disagreements=int(np.count_nonzero(clean_masks[str(lead)] ^ plus_masks[str(lead)])))
        print('WRIST_SCENE_PARTITION_MEASURED', part, len(rows), flush=True)
    return rows


def run(part):
    import torch
    from v259_gallery_attention import probe
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, old = checked(), reference.checked()
    previous = read(p['prior_runs'][part])
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    gallery = probe.checked()
    point = gallery['source_checkpoint']
    with TemporaryDirectory(dir='/tmp', prefix='researcher_wrist_scene_partition_') as temp:
        for suite in ('clean', 'plus'):
            subprocess.run([sys.executable, '-B', '-u', '-m', 'v411_wrist_scene_partition.study',
                            'render', str(part), suite, temp], check=True)
        receipts = {str(path): sha(path) for suite in ('clean', 'plus') for path in (out / suite).glob('*.json')}
        assert len(receipts) == 30
        assert {Path(path).name: h for path, h in receipts.items()} == {
            Path(path).name: h for path, h in previous['receipts'].items()}
        runtime = reference.regional.restored(out, old, point, gallery)
        fingerprint = FrozenCheckpointFingerprint()
        assert fingerprint(runtime.model) == point['fingerprint']
        runtime.model.requires_grad_(False)
        with torch.no_grad():
            rows = measure(runtime, old, previous, part, Path(temp), out)
        assert len(rows) == 40 and fingerprint(runtime.model) == point['fingerprint']
    assert not Path(temp).exists()
    write(out / 'completed.json', dict(plan=p['identity_sha256'], part=part, rows=rows, receipts=receipts,
                                       optimizer_updates=0, scored_rollouts=0, temporary_images_purged=True))


def audit(jobs):
    p, old = checked(), reference.checked()
    table, sources = [], {}
    for part, job in enumerate(jobs):
        slurm_done(job)
        path = BASE / f'GPU_{job}/completed.json'
        result = read(path)
        prior = read(p['prior_runs'][part])['rows']
        assert result['part'] == part and result['plan'] == p['identity_sha256']
        assert result['temporary_images_purged'] and result['optimizer_updates'] == result['scored_rollouts'] == 0
        assert len(result['receipts']) == 30 and all(sha(k) == v for k, v in result['receipts'].items())
        assert result['rows'].keys() == prior.keys() and len(prior) == 40
        for key, row in result['rows'].items():
            assert all(row['actions'][name] == prior[key]['actions'][name] for name in CONTROLS)
            anchor = np.asarray(row['actions']['matched_clean'])[:4, :3]
            errors = {name: float(np.sqrt(np.mean((np.asarray(cmds)[:4, :3] - anchor)**2)))
                      for name, cmds in row['actions'].items()}
            assert all(np.isfinite(list(errors.values())))
            table.append(dict(case=row['case'], task=row['task'], lead=row['lead'], errors=errors,
                              changed_pixels=row['changed_pixels'], mask_disagreements=row['mask_disagreements']))
        sources[str(path)] = sha(path)
    assert len(table) == 80 and len({(row['case'], row['lead']) for row in table}) == 80
    stats = {}
    for lead in p['leads']:
        group = [row for row in table if row['lead'] == lead]
        common = [row for row in group if row['case'] in old['historical_background_failed']]
        assert len(group) == 40 and len(common) == 24
        stats[lead] = {subset: {name: reference.regional.paired(rows, name, 'original_background')
                               for name in ('original_background', *SURFACES, 'all_wrist_context_rgb')}
                       for subset, rows in (('all', group), ('previously_shared_failures', common))}
    write(BASE / 'verified.json', dict(utc=now(), plan=p['identity_sha256'], rows=table, by_lead=stats,
                                       sources=sources, optimizer_updates=0, scored_rollouts=0))
    print('WRIST_SCENE_PARTITION_AUDITED', stats, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    commands.add_parser('freeze')
    commands.add_parser('fixture')
    commands.add_parser('run').add_argument('part', type=int, choices=(0, 1))
    commands.add_parser('audit').add_argument('jobs', nargs=2)
    ren = commands.add_parser('render')
    ren.add_argument('part', type=int, choices=(0, 1))
    ren.add_argument('suite', choices=('clean', 'plus'))
    ren.add_argument('temporary')
    args = vars(parser.parse_args())
    stage = args.pop('stage')
    {'freeze': freeze, 'fixture': fixture, 'run': run, 'audit': audit, 'render': render}[stage](**args)
