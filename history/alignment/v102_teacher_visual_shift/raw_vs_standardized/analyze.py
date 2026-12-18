import csv
import json
import os
import numpy as np
import torch
from v33.common import ROOT, digest, now, sha, write
from v102_teacher_visual_shift.common import BASE, ASSETS, plan
from v102_teacher_visual_shift.analyze import measure

HERE = BASE / 'raw_vs_standardized'


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(2)
    spec = json.loads((HERE / 'plan.json').read_text())
    assert spec['identity_sha256'] == digest({k: v for k, v in spec.items() if k != 'identity_sha256'})
    for name, expected in spec['sources'].items():
        assert sha(ROOT / name) == expected
    p = plan()
    original = json.loads((BASE / 'completed.json').read_text())
    assert original['status'] == 'completed_frozen_teacher_saved_visual_shift_GPU_CPU_verified'
    assert original['plan_sha256'] == p['identity_sha256'] == spec['parent_plan_sha256']
    gpu = json.loads((BASE / 'GPU_completed.json').read_text())
    assert sha(gpu['fields']) == gpu['fields_sha256']
    with np.load(gpu['fields'], allow_pickle=False) as data:
        raw = torch.from_numpy(data['fields'])
    stats = json.loads(open(p['teacher_stats']).read())
    assert stats['fitted_split'] == 'train' and sha(p['teacher_stats']) == p['teacher_stats_sha256']
    variants = {'raw': raw, 'train_standardized': (raw - torch.tensor(stats['mean'])) / torch.tensor(stats['std'])}
    index = {c['case_id']: i for i, c in enumerate(p['cases'])}
    clean = {(c['task_index'], c['init_state_id']): c['case_id'] for c in p['cases'] if c['suite'] == 'clean'}
    rows, controls = [], []
    for mode, fields in variants.items():
        base_metrics = {}
        for task in range(10):
            for v, name in enumerate(['external', 'wrist']):
                values = measure(fields[index[clean[task, 7]], v], fields[index[clean[task, 8]], v])
                base_metrics[task, name] = values
                controls.append(dict(readout=mode, task_index=task, view=name, **values))
        for pair in p['pairs']:
            for v, name in enumerate(['external', 'wrist']):
                values = measure(fields[index[pair['case_id']], v], fields[index[pair['reference_case_id']], v])
                control = base_metrics[pair['task_index'], name]
                ratios = {key + '_over_clean_state_change': values[key] / control[key] if control[key] > 1e-9 else None
                          for key in ['patch_MSE', 'spatial_relation_KL']}
                record = dict(readout=mode, case_id=pair['case_id'], reference_case_id=pair['reference_case_id'],
                              task_index=pair['task_index'], category=pair['category'], view=name,
                              state_and_proprio_paired=pair['state_and_proprio_paired'])
                record.update({**values, **ratios} if pair['state_and_proprio_paired'] else {k: None for k in [*values, *ratios]})
                rows.append(record)
    # Compare every retained case against the original CPU analysis. Different
    # CPU instruction sets may round matrix reductions differently; the metric
    # tolerance is fixed in this source before reading either set of results.
    with (ASSETS / 'paired_visual_shift.csv').open() as handle:
        prior = {(r['case_id'], r['view']): r for r in csv.DictReader(handle)}
    maximum_metric_difference = 0.
    for row in rows:
        if row['readout'] == 'train_standardized' and row['state_and_proprio_paired']:
            for key in ['patch_MSE', 'patch_cosine', 'pooled_cosine', 'spatial_relation_KL']:
                expected = float(prior[row['case_id'], row['view']][key])
                maximum_metric_difference = max(maximum_metric_difference, abs(row[key] - expected))
                assert np.isclose(row[key], expected, atol=1e-6, rtol=1e-5)
    output = ASSETS / 'raw_vs_standardized'
    assert not output.exists()
    output.mkdir()
    summaries = []
    for mode in variants:
        for category in ['Light Conditions', 'Background Textures', 'Sensor Noise']:
            for view in ['external', 'wrist']:
                valid = [r for r in rows if r['readout'] == mode and r['category'] == category and r['view'] == view and r['state_and_proprio_paired']]
                record = dict(readout=mode, category=category, view=view, cases=len(valid))
                for key in ['patch_cosine', 'pooled_cosine', 'spatial_relation_KL', 'patch_MSE_over_clean_state_change', 'spatial_relation_KL_over_clean_state_change']:
                    data = [r[key] for r in valid if r[key] is not None]
                    record[key + '_median'] = float(np.median(data)) if data else None
                    record[key + '_valid_cases'] = len(data)
                summaries.append(record)
    for name, values in [('per_case.csv', rows), ('clean_state_controls.csv', controls), ('summary.csv', summaries)]:
        with (output / name).open('w') as out:
            writer = csv.DictWriter(out, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    result = dict(status='completed_CPU_same_features_raw_vs_train_standardized', utc=now(),
                  CPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=spec['identity_sha256'],
                  parent_plan_sha256=p['identity_sha256'], original_standardized_rows_reproduced_with_fixed_CPU_tolerance=True,
                  maximum_standardized_metric_abs_difference=maximum_metric_difference, CPU_metric_atol=1e-6, CPU_metric_rtol=1e-5,
                  summaries=summaries, new_GPU_forwards=0, new_training_updates=0, new_rollouts=0,
                  scope='Static saved initial-input proxy, exposed visual devsubset; same raw features, not a policy intervention. Absolute MSE scales are not comparable. Ratios use different clean physical states, not a causal same-state baseline. Stable features may still lack action information.')
    write(HERE / 'completed.json', result)
    write(output / 'completed.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
