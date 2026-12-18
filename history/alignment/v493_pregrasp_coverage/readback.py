"""Measure clean-calibrated opportunities before the first sustained closing."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from v33.common import sha, write
from v425_clean_trajectory_switch import gate as dataset
from v487_grasp_transition_refresh import evaluate as reference


ROOT = Path(__file__).resolve().parent
STRIDE = 8
FIRST_CLOSE = 8
ARCHIVE = dataset.HERE / 'verified_140.json'
PHYSICS = ROOT.parent / 'v208_query_free_background_mechanics/verified_mechanics.json'
COMMON = ROOT.parent / 'v491_control_coverage_update/verified.json'


def sustained_close(commands):
    if len(commands) < FIRST_CLOSE:
        return None
    starts = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(commands, FIRST_CLOSE).all(axis=1))
    return int(starts[0]) if len(starts) else None


def path_distances(xyz):
    assert xyz.ndim == 2 and xyz.shape[1] == 3 and len(xyz) > 0 and np.isfinite(xyz).all()
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]


def original_demo(row, data_root):
    index = row['episode_index']
    path = data_root / f'episode_{index:06d}.parquet'
    loaded = pq.read_table(path, columns=['observation.state','action','frame_index'])
    assert np.array_equal(loaded['frame_index'].to_numpy(), np.arange(row['length']))
    xyz = np.asarray(loaded['observation.state'].to_pylist(), dtype=np.float64)[:, :3]
    grip = np.asarray(loaded['action'].to_pylist(), dtype=np.float64)[:, 6]
    assert np.isin(grip, (0., 1.)).all()
    event = sustained_close(grip < .5)
    if event is None:
        distance = None
    else:
        # Use the largest path length measured at the deployment observation stride.
        distance = float(max(path_distances(xyz[start:event+1:STRIDE])[-1]
                         for start in range(min(STRIDE, event+1))))
    return dict(episode=index, split=row['split'], close=event, distance=distance, source=str(path), sha256=sha(path))


def calibrate():
    manifest = dataset.read(dataset.SPLIT)
    root = dataset.ROOT / 'phase1/assets' / manifest['repo_id'] / 'data/chunk-000'
    groups = defaultdict(list)
    for row in manifest['episodes']:
        groups[dataset.label(row['instruction'])].append(original_demo(row, root))
    thresholds = {}
    assert len(groups) == 10
    assert Counter(member['split'] for entries in groups.values() for member in entries) == {'train':308, 'validation':71}
    for task, rows in groups.items():
        found = [x for x in rows if x['split'] == 'train' and x['close'] is not None]
        assert len(found) >= 12
        time = int(np.quantile([x['close'] for x in found], .95, method='higher')) + STRIDE
        travel = float(np.quantile([x['distance'] for x in found], .95, method='higher')) + .02
        thresholds[task] = dict(step=time, metres=travel, reference_episodes=len(found))
    return groups, thresholds


def crossings(steps, distances, executed_closed, limits):
    closure = sustained_close(executed_closed)
    permissible = np.asarray([step == 0 or not executed_closed[step-1] for step in steps],dtype=bool)
    if closure is not None:
        permissible &= steps < closure + FIRST_CLOSE
    steps, distances = steps[permissible], distances[permissible]
    late = steps > limits['step']
    long = distances > limits['metres']
    return {name: (int(steps[mask][0]) if mask.any() else None) for name, mask in
            [('elapsed', late), ('travelled', long), ('joint', late & long)]}


def main():
    assert sustained_close(np.asarray([False, True, True, False]+[True]*8)) == 4
    assert sustained_close(np.zeros(50,dtype=bool)) is None
    _, protocol = reference.checked()
    native = reference.raw_roster()
    cases = {row['case_id']: row for row in protocol['cases']}
    physical = {row['case']: row['query_free']['background'] for row in dataset.read(PHYSICS)['rows']}
    common = set(dataset.read(COMMON)['background_including_category_only']['never_solved'])
    assert len(common) == 23 and len(physical) == 40 and all(physical[key]['success']==native[key]['success'] for key in physical)
    groups, limits = calibrate()
    sources = {str(p): sha(p) for p in (Path(__file__), PHYSICS, COMMON, dataset.SPLIT, ARCHIVE, reference.PLAN)}
    rows = {}
    for case in dataset.read(ARCHIVE)['rows']:
        cid = case['case']
        native_case = native[cid]
        meta = Path(case['metadata']).parent
        trace = meta/'trajectory_route.jsonl'
        assert sha(trace) == case['trace_sha256']
        sources[str(trace)] = case['trace_sha256']
        end = case['switch_step']
        entries = [json.loads(line) for line in trace.read_text().splitlines()]
        usable = [row for row in entries if end is None or row['step'] <= end]
        steps = np.asarray([row['step'] for row in usable])
        assert np.array_equal(steps, np.arange(len(steps))*STRIDE)
        states = np.asarray([row['proprio'] for row in usable],dtype=np.float64)
        original_path = Path(native_case['metadata']).with_name('actions.npy')
        assert sha(original_path) == native_case['executed_action_array_sha256']
        sources[str(original_path)] = native_case['executed_action_array_sha256']
        original = np.load(original_path,allow_pickle=False)
        compared = np.load(meta/'actions.npy',allow_pickle=False)
        stop = end if end is not None else len(original)
        np.testing.assert_array_equal(original[:stop], compared[:stop])
        if end is None:
            assert len(original) == len(compared)
        assert np.isin(original[:,6],(-1,1)).all()
        close = sustained_close(original[:,6]>0)
        task_name = dataset.label(dataset.read(cases[cid]['canonical_start_reference'])['instruction'])
        choices = crossings(steps,path_distances(states[:,:3]),original[:,6]>0,limits[task_name])
        contact = physical.get(cid,{}).get('first_contact')
        rows[cid] = dict(category=case['category'], original_success=bool(native_case['success']), common=cid in common,
                         closure=close, censored=end, first_contact=contact, triggers=choices)
    assert set(rows) == set(cases) and len(rows) == 140
    categories = ('Clean','Light Conditions','Background Textures','Sensor Noise','Plus','Common background failures')
    totals = {}
    for key in categories:
        group = [row for row in rows.values() if row['category']==key or key=='Plus' and row['category']!='Clean'
                 or key=='Common background failures' and row['common']]
        info = dict(cases=len(group),censored=sum(row['censored'] is not None for row in group))
        for rule in ('elapsed','travelled','joint'):
            matching = [row for row in group if row['triggers'][rule] is not None]
            info[rule] = dict(cases=len(matching), native_success=sum(row['original_success'] for row in matching),
                              known_executed_first_contact=sum(row['first_contact'] is not None and
                                                    row['first_contact'] <= row['triggers'][rule] for row in matching))
        totals[key] = info
    validation = [dict(row,task=task) for task, items in groups.items() for row in items if row['split']=='validation']
    held = dict(episodes=len(validation), missing_close=sum(row['close'] is None for row in validation),
                elapsed=sum(row['close'] is not None and row['close']>limits[row['task']]['step'] for row in validation),
                travelled=sum(row['distance'] is not None and row['distance']>limits[row['task']]['metres'] for row in validation))
    write(ROOT/'verified.json',dict(sources=sources, calibration=limits, clean_development_validation=held,
          clean_data=groups, reports=totals, rows=rows, new_rollouts=0, new_policy_updates=0, formal_holdout_opened=False))
    print('PREGRASP_OPPORTUNITIES',totals,'isolated demonstrations',held,flush=True)


if __name__ == '__main__':
    main()
