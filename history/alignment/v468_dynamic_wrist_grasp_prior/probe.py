"""Project a clean-derived grasp ellipsoid into the moving wrist camera."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from v33.common import digest, sha, write
from v142_projected_grasp import camera_geometry as geometry
from v463_clean_grasp_target_prior import cue, projection


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
SUPPORT = cue.SUPPORT
ROSTER = projection.probe.PLAN
TRUTH = projection.probe.ROOT / 'verified.json'
LEADS = (8, 16, 32, 64)
GRID = projection.GRID
read = projection.read


def ellipsoid_mask(region, xyz, rotation, fovy):
    scale = np.tan(np.deg2rad(fovy) / 2)
    # Positions cover each token with nine evenly spaced ray samples.
    rays = (1 - 2 * (np.arange(3 * GRID) + .5) / (3 * GRID)) * scale
    x, y = np.meshgrid(rays, rays, indexing='xy')
    direction = np.stack((x, y, np.full_like(x, -1.)), axis=-1) @ rotation.T
    radii = np.asarray(region['radii'])
    origin = (xyz - np.asarray(region['center'])) / radii
    unit = direction / radii
    a = np.square(unit).sum(axis=-1)
    b = unit @ origin
    c = origin @ origin - 1
    discriminant = np.square(b) - a * c
    positive = -b + np.sqrt(np.maximum(discriminant, 0)) > 0
    grid = positive & (discriminant >= 0)
    return grid.reshape(GRID, 3, GRID, 3).any(axis=(1, 3))


def geometry_check():
    loc, rot = np.zeros(3), np.eye(3)
    small = dict(center=[0, 0, -1], radii=[.12, .12, .12])
    centered = ellipsoid_mask(small, loc, rot, 90)
    assert np.array_equal(centered, centered[::-1, ::-1]) and 0 < centered.sum() < 12
    behind = ellipsoid_mask(dict(small, center=[0, 0, 1]), loc, rot, 90)
    inside = ellipsoid_mask(dict(small, center=[0, 0, 0]), loc, rot, 90)
    assert not behind.any() and inside.all()
    right = ellipsoid_mask(dict(small, center=[-.5, 0, -1]), loc, rot, 90)
    assert right[:, GRID//2:].any() and not right[:, :GRID//2].any()


def freeze():
    assert not PLAN.exists()
    geometry_check()
    roster, reference, support = map(read, (ROSTER, TRUTH, SUPPORT))
    assert reference['plan'] == roster['identity'] and support['training_reference_count'] == 308
    assert support['plus_inputs'] == support['optimizer_updates'] == 0
    axes = geometry.BASE / 'dataset_pixel_axes.json'
    assert read(axes)['only_original_clean_images'] and read(axes)['signs'] == [-1, -1]
    held = [r for r in roster['roster'] if r['split'] == 'validation']
    assert len(held) == len({r['episode'] for r in held}) == 71
    files = (Path(__file__), ROSTER, TRUTH, SUPPORT, cue.CAMERA, cue.SPLIT, axes, Path(geometry.__file__),
             Path(projection.__file__), Path(projection.probe.__file__), Path(geometry.read_episode.__code__.co_filename))
    p = dict(held=held, leads=LEADS, grid=GRID, subrays_per_cell=9,
             sources={str(f):sha(f) for f in files}, plus_inputs=0, optimizer_updates=0, new_rollouts=0,
             inputs='Task and current end-effector pose to derive wrist camera. Future clean positions for scoring only.',
             controls='Project bounding box to wrist, exact ellipsoid rays, equal-area shift by seven on both axes.',
             metric='Coverage of demonstrated first sustained close point in the wrist view and region size.')
    p['identity'] = digest(p)
    write(PLAN, p)
    print('CLEAN_DYNAMIC_WRIST_LOCKED', p['identity'], flush=True)


def usable(mask):
    return np.zeros_like(mask) if mask.all() else mask


def observe(current, region, view, demonstrated):
    xyz, rotation = geometry.point_and_rotation(current, view, 'wrist')
    valid, target, _ = geometry.project(demonstrated, xyz, rotation, view['fovy'])
    bbox, _ = projection.project_cells(region, dict(world_xyz=xyz, world_rotation=rotation, fovy=view['fovy']))
    rays = ellipsoid_mask(region, xyz, rotation, view['fovy'])
    raw_areas = dict(box=int(bbox.sum()), rays=int(rays.sum()))
    masks = dict(box=usable(bbox), rays=usable(rays), shifted=np.roll(usable(rays), (7, 7), axis=(0, 1)))
    assert masks['rays'].sum() == masks['shifted'].sum()
    cell = None
    if valid:
        x, y = np.clip(np.floor((1 - np.asarray(target)) * GRID / 2).astype(int), 0, GRID - 1)
        cell = (int(y), int(x))
    stats = {name:dict(cells=int(mask.sum()), hit=bool(mask[cell]) if cell is not None else None)
             for name, mask in masks.items()}
    return cell, stats, raw_areas


def run():
    p = read(PLAN)
    assert p['identity'] == digest({k:v for k,v in p.items() if k != 'identity'})
    assert all(sha(f) == h for f, h in p['sources'].items())
    targets = {r['episode']:r for r in read(TRUTH)['rows']}
    calibration = read(cue.CAMERA)['camera_calibration']
    regions = read(SUPPORT)['per_task_regions']
    instruction = {r['task_index']:r['instruction'] for r in read(cue.SPLIT)['episodes'] if r['split'] == 'train'}
    assert len(instruction) == 10
    rows, unavailable = [], []
    for spec in p['held']:
        f = Path(spec['parquet'])
        assert sha(f) == spec['sha256']
        data = SimpleNamespace(root=f.parents[2])
        episode = dict(episode_index=spec['episode'], length=spec['length'])
        assert data.root / 'data' / 'chunk-000' / f"episode_{episode['episode_index']:06d}.parquet" == f
        states, commands = geometry.read_episode(data, episode)
        event = projection.probe.first_approach(commands)
        ref = targets[spec['episode']]
        assert event == ref['close_step'] and np.array_equal(states[event, :3], ref['close_position'])
        task = spec['task']
        view = calibration[instruction[task]]['geometry']['wrist']
        for lead in p['leads']:
            if event < lead:
                unavailable.append(dict(episode=spec['episode'], lead=lead, event=event))
                continue
            coarse, stats, raw = observe(states[event-lead, :6], regions[str(task)], view, states[event, :3])
            rows.append(dict(episode=spec['episode'], task=task, lead=lead, target_cell=coarse,
                             arms=stats, raw_areas=raw))
    assert len(rows) + len(unavailable) == 71 * len(p['leads'])
    summary = {}
    for lead in p['leads']:
        group = [r for r in rows if r['lead'] == lead]
        visible = [r for r in group if r['target_cell'] is not None]
        summary[lead] = dict(cases=len(group), visible=len(visible), arms={name:dict(
            median_cells=float(np.median([r['arms'][name]['cells'] for r in group])),
            hits=sum(r['arms'][name]['hit'] for r in visible),
            nonempty=sum(r['arms'][name]['cells'] > 0 for r in group),
            p90_cells=float(np.quantile([r['arms'][name]['cells'] for r in group], .9)))
            for name in ('box', 'rays', 'shifted')})
    out = ROOT / 'verified.json'
    assert not out.exists()
    write(out, dict(plan=p['identity'], rows=rows, unavailable=unavailable, summary=summary,
                    geometry_checks_passed=True, plus_inputs=0, optimizer_updates=0, new_rollouts=0))
    print('CLEAN_DYNAMIC_WRIST_MEASURED', summary, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'run'))
    {'freeze':freeze,'run':run}[cli.parse_args().stage]()
