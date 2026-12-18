"""CPU-only complete paired measurements, including nonmatching state records."""
import csv
import json
import os
import numpy as np
import torch
from torch.nn import functional as F
from v33.common import now, write, sha
from v97_temporal_correspondence.objective import relations, bidirectional_KL
from .common import BASE, ASSETS, plan


def measure(a, b):
    assert a.shape == b.shape == (64, 1024)
    rel_a, rel_b = relations(a[None, None], a[None, None]), relations(b[None, None], b[None, None])
    return dict(patch_MSE=float((a - b).square().mean()),
                patch_cosine=float(F.cosine_similarity(a, b, dim=-1).mean()),
                pooled_cosine=float(F.cosine_similarity(a.mean(0), b.mean(0), dim=0)),
                spatial_relation_KL=float(.5 * (bidirectional_KL(rel_a, rel_b) + bidirectional_KL(rel_b, rel_a))))


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(2)
    p = plan()
    gpu = json.loads((BASE / 'GPU_completed.json').read_text())
    assert gpu['plan_sha256'] == p['identity_sha256'] and gpu['teacher_all_frozen'] and gpu['encoder_preserves_RNG']
    assert sha(gpu['fields']) == gpu['fields_sha256'] and gpu['teacher_stats_unchanged']
    assert sha(p['teacher_stats']) == p['teacher_stats_sha256']
    with np.load(gpu['fields'], allow_pickle=False) as data:
        raw = data['fields']
    assert raw.shape == (140, 2, 64, 1024) and raw.dtype == np.float32 and np.isfinite(raw).all()
    stats = json.loads(open(p['teacher_stats']).read())
    assert stats['fitted_split'] == 'train'
    fields = (torch.from_numpy(raw) - torch.tensor(stats['mean'])) / torch.tensor(stats['std'])
    assert bool(torch.isfinite(fields).all())
    index = {c['case_id']: i for i, c in enumerate(p['cases'])}
    rows = []
    for pair in p['pairs']:
        # Recheck actual source arrays, rather than relying only on an earlier boolean.
        c = next(c for c in p['cases'] if c['case_id'] == pair['case_id'])
        ref = next(c for c in p['cases'] if c['case_id'] == pair['reference_case_id'])
        for record in [c, ref]:
            assert sha(record['simulator_state_path']) == record['simulator_state_sha256']
            assert sha(record['input_npz']) == record['input_sha256']
        exact = np.array_equal(np.load(c['simulator_state_path']), np.load(ref['simulator_state_path']))
        assert exact == pair['checks']['simulator_state_exact']
        for view, name in enumerate(['external', 'wrist']):
            row = dict(case_id=pair['case_id'], reference_case_id=pair['reference_case_id'],
                       task_index=pair['task_index'], category=pair['category'], view=name,
                       state_and_proprio_paired=pair['state_and_proprio_paired'])
            values = measure(fields[index[pair['case_id']], view], fields[index[pair['reference_case_id']], view])
            row.update(values if pair['state_and_proprio_paired'] else {k: None for k in values})
            rows.append(row)
    clean_rows = []
    for task in range(10):
        refs = {c['init_state_id']: c['case_id'] for c in p['cases'] if c['suite'] == 'clean' and c['task_index'] == task}
        assert set(refs) == {7, 8}
        for view, name in enumerate(['external', 'wrist']):
            clean_rows.append(dict(task_index=task, view=name, reference='different_clean_initialization_7_vs8',
                                   **measure(fields[index[refs[7]], view], fields[index[refs[8]], view])))
    summary = []
    for category in ['Light Conditions', 'Background Textures', 'Sensor Noise']:
        for view in ['external', 'wrist']:
            valid = [r for r in rows if r['category'] == category and r['view'] == view and r['state_and_proprio_paired']]
            record = dict(category=category, view=view, state_paired_cases=len(valid), independent_tasks=len({r['task_index'] for r in valid}))
            for metric in ['patch_MSE', 'patch_cosine', 'pooled_cosine', 'spatial_relation_KL']:
                record[metric + '_mean'] = float(np.mean([r[metric] for r in valid])) if valid else None
                record[metric + '_median'] = float(np.median([r[metric] for r in valid])) if valid else None
            summary.append(record)
    for filename, values in [('paired_visual_shift.csv', rows), ('clean_state_variation.csv', clean_rows), ('summary.csv', summary)]:
        path = ASSETS / filename
        assert not path.exists()
        with path.open('w') as out:
            writer = csv.DictWriter(out, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    result = dict(status='completed_frozen_teacher_saved_visual_shift_GPU_CPU_verified', utc=now(),
                  CPU_job=os.environ['SLURM_JOB_ID'], GPU_job=gpu['GPU_job'], plan_sha256=p['identity_sha256'],
                  teacher_fields_sha256=gpu['fields_sha256'], per_case_rows=len(rows),
                  valid_state_pairs=sum(x['state_and_proprio_paired'] for x in p['pairs']),
                  all_pairs_included_without_outcome_selection=True, summary=summary,
                  teacher_stats_fitted_only_on_clean_train=True, optimizer_updates=0, new_rollouts=0,
                  scope=p['scope'], interpretation=p['interpretation'])
    write(BASE / 'completed.json', result)
    write(ASSETS / 'CPU_completed.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
