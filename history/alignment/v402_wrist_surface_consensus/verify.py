"""Compare fixed and current-frame metric scale on the wider wrist atlas."""

from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v400_rgb_occlusion_guard import study as depth
from v401_wrist_surface_atlas import preflight as atlas


BASE = Path(__file__).resolve().parent
FIT = atlas.BASE/'clean_atlas.json'
FIXED = depth.BASE/'verified.json'
COLOR_LIMIT = 16
MIN_PIXELS = 256
GRID_IDS = np.floor(atlas.RASTER*14).astype(int)
GRID_IDS = GRID_IDS[:,None]*14+GRID_IDS[None,:]


def project(pose, rig, table, codes, colors):
    xy, z, visible = atlas.layout(pose, rig, table, atlas.RASTER_UV)
    picked = atlas.id_grid(xy[visible])
    order = np.searchsorted(codes, picked).clip(0, len(codes)-1)
    match = codes[order] == picked
    available = np.zeros_like(visible)
    available[visible] = match
    expected = np.zeros((256,256,3), dtype=np.float32)
    expected[available] = colors[order[match]]
    return available, z, expected


def measure(original, pred, map_valid, z, color, foreground, fixed):
    ratio = z[map_valid] / pred[map_valid]
    frame_scale = float(np.median(ratio)) if len(ratio) >= MIN_PIXELS else fixed
    changed = map_valid & (abs(original.astype(np.float32)-color) > COLOR_LIMIT).any(-1)
    data = dict(projection_pixels=int(map_valid.sum()), frame_scale=frame_scale)
    for name, scale in [('fixed', fixed), ('per_frame', frame_scale)]:
        table = map_valid & (abs(pred*scale-z) <= depth.TABLE_TOLERANCE)
        edits = table & changed
        data[name] = dict(kept=int(table.sum()), potential_foreground_support=int((table&foreground).sum()),
                          would_edit=int(edits.sum()), would_edit_foreground=int((edits&foreground).sum()))
    return data


def fixture():
    rgb = np.zeros((40,40,3), dtype=np.uint8)
    truth = np.full((40,40), .40)
    plane = np.full_like(truth, .80)
    plane[:10] = .40
    g = plane == .40
    color = np.full_like(rgb, 23)
    result = measure(rgb, plane, np.ones_like(g), truth, color, g, 1.)
    assert result['frame_scale'] == .5 and result['fixed']['would_edit_foreground'] == 400
    assert result['per_frame']['would_edit_foreground'] == 0 and result['per_frame']['would_edit'] == 1200


def run():
    import torch

    allocation()
    fixture()
    assert 'H100' in torch.cuda.get_device_name().upper()
    data, episodes, _, annotations, _, physically_held, full_held, _ = depth.scopes()
    choice = depth.read(FIXED)
    reference = depth.read(FIT)
    check = depth.read(atlas.BASE/'verified.json')
    assert check['plan'] == reference['plan'] and check['no_plus_inputs']
    fixed = choice['scale']
    p = dict(utc=now(), hold_frames=full_held, guard_metric_tolerance=depth.TABLE_TOLERANCE,
             rgb_absolute_channel_deviation=COLOR_LIMIT, min_frame_projection=MIN_PIXELS,
             rule='frame median of calibrated table Z over positive DA3 metric depth within training atlas support',
             sources={str(f):sha(f) for f in (Path(__file__), BASE/'GPU.sbatch', FIT, FIXED, atlas.BASE/'verified.json',
                                            depth.PLAN, depth.geometry.CLEAN, depth.geometry.MASKS,
                                            depth.SOURCE/'model.safetensors')},
             scored_rollouts=0, policy_updates=0)
    p['identity_sha256'] = digest(p)
    out = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    write(out/'plan.json', p)
    palettes = {}
    for task, bank in reference['cells'].items():
        order = sorted((int(key), value) for key, value in bank.items())
        ids, arrays = zip(*order, strict=True)
        palettes[int(task)] = np.asarray(ids), np.asarray(arrays)
    rigs = depth.geometry.rigs()
    root = depth.geometry.ROOT/'phase1/assets'/data['repo_id']
    by_episode = defaultdict(list)
    for ep, frame in full_held:
        by_episode[ep].append(frame)
    torch.set_num_threads(4)
    with torch.inference_mode():
        model = depth.build_model()
    print('SURFACE_CONSENSUS_DA3_LOADED', len(full_held), flush=True)
    rows = []
    for ep, fs in sorted(by_episode.items()):
        task = episodes[ep]['task_index']
        assert episodes[ep]['split']=='validation'
        rig, table = rigs[episodes[ep]['instruction']]
        sampled = list(atlas.samples(root, [(ep,f) for f in fs]))
        assert [key[1] for key, _, _ in sampled] == fs
        for i in range(0,len(sampled),8):
            batch = sampled[i:i+8]
            values, _ = depth.predict(model,[image for _,image,_ in batch],rig['wrist']['fovy'])
            for (key, image, pose), pred in zip(batch, values, strict=True):
                support, z, rgb = project(pose,rig,table,*palettes[task])
                fg = annotations[ep][key[1]][GRID_IDS]
                rows.append(dict(episode=ep, frame=key[1], task=task,
                                 previous_physical_support_window=key in physically_held,
                                 **measure(image,pred,support,z,rgb,fg,fixed)))
    assert len(rows)==810
    old = {(row['episode'],row['frame']):row['support'] for row in check['rows']}
    assert all(old[(row['episode'],row['frame'])]==row['projection_pixels'] for row in rows
               if row['previous_physical_support_window'])
    results = {name: dict(
                   median_kept_image_fraction=float(np.median([r[name]['kept']/256**2 for r in rows])),
                   median_original_projection_fraction_kept=float(np.median([r[name]['kept']/max(1,r['projection_pixels']) for r in rows])),
                   frames_would_edit=sum(r[name]['would_edit']>0 for r in rows),
                   frames_would_edit_labeled_cells=sum(r[name]['would_edit_foreground']>0 for r in rows),
                   edits=sum(r[name]['would_edit'] for r in rows),
                   edits_in_labeled_cells=sum(r[name]['would_edit_foreground'] for r in rows))
               for name in ('fixed','per_frame')}
    write(out/'completed.json',dict(plan=p['identity_sha256'],summary=results,rows=rows,policy_updates=0,
                                     scored_rollouts=0,no_plus_observations=True))
    print('CLEAN_WRIST_SURFACE_CONSENSUS',results,flush=True)


if __name__ == '__main__':
    run()
