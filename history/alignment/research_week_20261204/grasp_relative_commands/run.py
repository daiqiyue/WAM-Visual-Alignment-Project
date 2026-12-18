"""Measure how much a clean-trained object estimate explains native action errors."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from v3.evaluate import Policy
from wrappers.models import CurrentObservation
from v499_authorized_ice_evaluation.dispatch import live_allocation
from research_week_20261204.local_grasp_likelihood.run import Extractor, clean_source, read, sha, save_csv
from research_week_20261204.local_grasp_likelihood.geometry import (
    descriptors, OFFSETS, fit, predict, target_density,
)
from research_week_20261204.next_hand_supervision.run import ridge

HERE = Path(__file__).resolve().parent
ALIGN = HERE.parents[1]
LOCAL = HERE.parent / 'local_grasp_likelihood'
VISUAL = ('position_prior', 'memory', 'dino', 'dino_shuffled')
CONTROLS = ('native', 'state_action', 'position_prior', 'memory', 'dino_shuffled')


def positions(grids, states, calibration, xyz, training, test):
    points = np.median(xyz[training], axis=0) + OFFSETS
    labels = target_density(points, xyz[training])
    prior = labels.mean(0)
    x = [descriptors(g, state, calibration, points)[0] for g, state in zip(grids, states)]
    output = {'position_prior': np.tile(prior @ points, (len(test), 1))}
    for method, field in [('dino', 'dino'), ('memory', 'memory'), ('dino_shuffled', 'dino')]:
        design = np.array([x[i][field] for i in training])
        response = np.roll(labels, 1, axis=0) if method == 'dino_shuffled' else labels
        weights = fit(design, response, prior)
        output[method] = np.array([predict(x[i][field], prior, weights) @ points for i in test])
    return output


def read_commands(record, step):
    source = ALIGN.parent / record['source_input']
    assert sha(source) == record['source_input_sha256']
    with np.load(source, allow_pickle=False) as a:
        steps = np.arange(step, step + 4)
        indices = np.searchsorted(a['raw_frames'], steps)
        assert np.array_equal(a['raw_frames'][indices], steps)
        return a['expert_actions'][indices, :3].flatten()


@torch.no_grad()
def main():
    lock = read(HERE / 'lock.json')
    assert all(sha(f) == h for f, h in lock['sources'].items())
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    job = live_allocation()['JobId']
    out = HERE / ('GPU_' + job)
    out.mkdir()
    names, truths, old, calibrations = clean_source()
    records = read(ALIGN / 'v318_original_grasp_events/plan.json')['tasks']
    with (LOCAL / 'GPU_7549991/cases.csv').open() as f:
        saved = {(int(r['task']), int(r['case']), r['model']):
                 [float(r['pred_' + axis]) for axis in 'xyz'] for r in csv.DictReader(f)}
    with (HERE.parent / 'local_grasp_action/GPU_7550205/cases.csv').open() as f:
        native_errors = {(int(r['task']), int(r['episode'])): float(r['translation'])
                         for r in csv.DictReader(f) if r['method'] == 'native'}
    rows, sources, per_task = [], [], []
    seen = set()
    with TemporaryDirectory() as tmp:
        rt = Extractor(Path(tmp) / 'runtime')
        policy = Policy(rt.rt)
        for t in range(10):
            entries = old[str(t)]
            ids = np.array([r['sample']['episode'] for r in entries])
            assert not seen.intersection(ids) and len(set(ids)) == len(ids)
            seen.update(ids)
            rec = {r['episode']: r for r in records[str(t)]['records']}
            receipt, = (ALIGN / 'v320_contact_lead_visual_probe').glob(f'CPU_*_t{t}/completed.json')
            src = read(receipt)
            assert sha(src['archive']) == src['archive_sha256']
            with np.load(src['archive']) as a:
                states, rgb = a['states'], a['rgb']
            train = np.array(sorted((i for i,r in enumerate(entries) if r['sample']['split']=='train'), key=lambda i: ids[i]))
            val = np.array([i for i,r in enumerate(entries) if r['sample']['split']=='validation'])
            assert len(train) + len(val) == len(entries)
            xyz, commands, native, grids = [], [], [], []
            for i, entry in enumerate(entries):
                s = entry['sample']
                obs = CurrentObservation(rgb[i,0], rgb[i,1], states[i], names[t])
                xyz.append(truths[ids[i], s['frame'], s['target']])
                commands.append(read_commands(rec[ids[i]], s['frame']))
                policy.reset()
                native.append(policy.action(obs, 7)[:4,:3].flatten().copy())
                grid, pooled = rt.grids(obs, 320000 + 2000 * int(ids[i]) + s['frame'], i == 0)
                for m in ('dino','memory'):
                    np.testing.assert_allclose(pooled[m],entry[m],atol=1e-5,rtol=1e-5)
                grids.append(grid)
            xyz, commands, native = map(np.asarray, (xyz, commands, native))
            estimate = {m: np.full_like(xyz, np.nan) for m in VISUAL}
            cal = calibrations[names[t]]['geometry']
            folds = [train[k::5] for k in range(5)]
            for test in [*folds, val]:
                training = train[~np.isin(train, test)]
                assert not np.intersect1d(training, test).size
                for m,v in positions(grids, states, cal, xyz, training, test).items():
                    estimate[m][test] = v
            estimate['oracle_body'] = xyz
            base = np.column_stack((states, native))
            preds = {'native': native[val], 'state_action':native[val] + ridge(base[train], (commands-native)[train], base[val])}
            for m, position in estimate.items():
                if m in VISUAL:
                    np.testing.assert_allclose(position[val], [saved[t,ids[i],m] for i in val], atol=1e-7,rtol=0)
                assert np.isfinite(position).all()
                design = np.column_stack((base, (position - states[:,:3]) * 100))
                preds[m] = native[val] + ridge(design[train], (commands-native)[train], design[val])
            for m, values in preds.items():
                for i, pred in zip(val, values):
                    err = float(np.abs(pred - commands[i]).mean())
                    if m == 'native':
                        np.testing.assert_allclose(err, native_errors[t,ids[i]], atol=1e-7,rtol=0)
                    rows.append(dict(task=t, episode=int(ids[i]), method=m, translation_mae=err,
                                     change=float(np.abs(pred-native[i]).mean())))
            # Small per-window records allow independent CPU checks with no image or model rerun.
            for i,r in enumerate(entries):
                sources.append(dict(task=t,episode=int(ids[i]),split=r['sample']['split'],frame=r['sample']['frame'],
                                    state=states[i].tolist(),native=native[i].tolist(),expert=commands[i].tolist(),
                                    positions={m:pos[i].tolist() for m,pos in estimate.items()}))
            print('Verified clean task', t, len(train), len(val), flush=True)
        rt.verify()
    assert sum(r['split']=='train' for r in sources)==308 and len(sources)==378 and len(rows)==70*7
    save_csv(out / 'cases.csv', rows)
    (out/'clean_windows.json').write_text(json.dumps(sources))
    for t in range(10):
        for m in preds:
            part=[r for r in rows if r['task']==t and r['method']==m]
            per_task.append(dict(task=t,method=m,episodes=len(part),mae=np.mean([r['translation_mae'] for r in part])))
    save_csv(out/'tasks.csv',per_task)
    means={m:float(np.mean([r['translation_mae'] for r in rows if r['method']==m])) for m in preds}
    receipt=dict(train=308,validation=70,action_mae=means,passed=means['dino']<min(means[m] for m in CONTROLS),
                 policy_updates=0,new_rollouts=0,lock_sha256=sha(HERE/'lock.json'),
                 sources={n:sha(out/n) for n in ('clean_windows.json','cases.csv','tasks.csv')})
    (out/'completed.json').write_text(json.dumps(receipt,indent=2))
    print(receipt)

if __name__=='__main__':
    main()
