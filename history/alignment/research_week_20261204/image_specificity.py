"""Evaluate whether a validation observation matches its own frozen target preferentially."""
import csv
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import torch

from teacher_mean_alignment.objective import FrozenMeanReadout
from teacher_mean_alignment.train import checked
from teacher_mean_alignment.training_core import supervised_action
from v6.data import Windows
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v124_future_noise_medoid.screen import checked as base_plan, restore
from v499_authorized_ice_evaluation.dispatch import live_allocation
from .case_exposure import HERE, read, sha


def save_table(path, rows):
    with path.open('x', newline='') as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def matching_errors(student, targets, records, arm):
    rows = []
    for i, record in enumerate(records):
        own = ((student[i] - targets[i]) ** 2).mean(axis=1)
        wrong = ((student[i] - targets[record['other_indices']]) ** 2).mean(axis=(0, 2))
        for view, camera in enumerate(('external', 'wrist')):
            rows.append(dict(arm=arm, index=i, episode=record['episode'], task=record['task'],
                             phase=record['phase'], camera=camera, negatives=len(record['other_indices']),
                             matched_mse=own[view], wrong_mse=wrong[view], margin=wrong[view]-own[view]))
    return rows


def summarize(rows):
    episodes = {}
    for row in rows:
        key = (row['arm'], row['camera'], row['episode'])
        episodes.setdefault(key, []).append(row['margin'])
    assert all(len(values) == 2 for values in episodes.values())
    margins = {key:mean(values) for key, values in episodes.items()}
    summaries = []
    for arm in ('common_start', 'mean_none', 'mean_task', 'mean_teacher'):
        for camera in ('external', 'wrist'):
            group = [r for r in rows if r['arm'] == arm and r['camera'] == camera]
            eps = sorted({r['episode'] for r in group})
            assert len(group) == 142 and len(eps) == 71
            comparisons = {}
            for control in ('common_start','mean_none','mean_task'):
                differences = [margins[arm,camera,e]-margins[control,camera,e] for e in eps]
                comparisons[control] = dict(mean_delta=float(mean(differences)), episodes_higher=int(sum(x>0 for x in differences)))
            summaries.append(dict(arm=arm,camera=camera,matched_mse=mean(r['matched_mse'] for r in group),
                wrong_mse=mean(r['wrong_mse'] for r in group),margin=mean(margins[arm,camera,e] for e in eps),
                episodes_positive=int(sum(margins[arm,camera,e]>0 for e in eps)),comparisons=comparisons))
    return summaries


@torch.no_grad()
def main():
    allocation = live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = read(HERE/'image_specificity_plan.json')
    assert all(sha(path) == expected for path, expected in plan['sources'].items())
    records = plan['windows']
    midpoint = HERE/'matched_midpoint_CPU_7533016'
    calibration = read(HERE.parent/'teacher_mean_alignment/calibration_plan.json')
    targeter = FrozenMeanReadout(calibration['readout'], 'cuda')
    asset = calibration['feature_asset']
    assert sha(asset['path']) == asset['sha256']
    with np.load(asset['path'], allow_pickle=False) as archive:
        x = torch.from_numpy(archive['teacher_mean'][924:].copy()).cuda()
        y = torch.from_numpy(archive['native_mean'][924:].transpose(0,2,1,3,4).copy()).cuda()
    targets = []
    common = []
    for i, rec in enumerate(records):
        targets.append(targeter.target(x[i:i+1], [rec['task']])[0].flatten(1).double().cpu().numpy())
        common.append(targeter.normalize_student(y[i:i+1], [rec['task']])[0].flatten(1).double().cpu().numpy())
    targets = np.stack(targets)
    assert targets.shape == (142,2,6144)
    rows = matching_errors(np.stack(common), targets, records, 'common_start')
    initial = read(read(midpoint/'mean_none.json')['validation']['0'])['windows']
    for r in rows:
        view = ('external','wrist').index(r['camera'])
        assert abs(r['matched_mse'] - initial[r['index']]['teacher_mean_MSE'][view]) <= 1e-5
    out = HERE/('image_specificity_GPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    validation = Windows('validation')
    fixture = validation.get(0)['current']
    with TemporaryDirectory() as temp:
        rt = restore(Path(temp)/'runtime',base_plan())
        for arm in plan['arms']:
            evidence = read(midpoint/(arm+'.json'))
            policy_plan = checked(arm)
            segment_path, = [p for p in evidence['sources']
                if p.endswith('/completed.json') and Path(p).parent.name.endswith('_attempt_5') and Path(p).parent.parent.name==arm]
            assert sha(segment_path)==evidence['sources'][segment_path]
            segment = read(segment_path)
            receipt = evidence['permanent_checkpoint']
            assert segment['bundle']['permanent']==receipt and segment['end_update_offset']==10000
            weights = load(receipt,rt,policy_plan)
            assert weights['step']==20000 and len(weights['parameters'])==336
            del weights
            assert fingerprint(rt.model)==segment['fingerprint'] and rt.teacher is None
            rt.model.eval()
            original_action = np.asarray(segment['physical_action'],dtype=segment['physical_action_dtype'])
            np.testing.assert_array_equal(rt.predict_action(fixture,81),original_action)
            measured = read(evidence['validation']['10000'])['windows']
            student = []
            for rec, old in zip(records, measured, strict=True):
                i = rec['index']
                item = validation.get(i)
                assert item['split']=='validation' and item['key']==old['key']==rec['key']
                assert item['episode_index']==rec['episode'] and item['task_index']==rec['task']
                action, _, mu = supervised_action(rt,item,i)
                assert float(action)==old['action_fm']
                z = targeter.normalize_student(mu,[rec['task']])[0].flatten(1).double().cpu().numpy()
                assert np.max(np.abs((z**2).mean(1)-old['task_mean_MSE'])) <= 1e-5
                assert np.max(np.abs(((z-targets[i])**2).mean(1)-old['teacher_mean_MSE'])) <= 1e-5
                student.append(z)
            rows.extend(matching_errors(np.stack(student),targets,records,arm))
            assert fingerprint(rt.model)==segment['fingerprint'] and rt.model.action_model._memories is None
            np.testing.assert_array_equal(rt.predict_action(fixture,81),original_action)
            print('Verified checkpoint and all 142 matched observations',arm,flush=True)
    assert len(rows)==4*142*2 and all(np.isfinite(r['margin']) for r in rows)
    save_table(out/'window_errors.csv',rows)
    summary=summarize(rows)
    with (out/'completed.json').open('x') as stream:
        json.dump(dict(job=os.environ['SLURM_JOB_ID'],allocation=allocation,plan_sha256=sha(HERE/'image_specificity_plan.json'),
                  results=summary,window_csv_sha256=sha(out/'window_errors.csv'),optimizer_updates=0,
                  new_rollouts=0,clean_validation_forward_calls=426),stream,indent=2)


if __name__=='__main__':
    main()
