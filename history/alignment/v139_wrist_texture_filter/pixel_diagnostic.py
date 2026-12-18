"""Describe the already locked filter on previously recorded state-paired starts."""

from functools import lru_cache
from statistics import median

import cv2
import numpy as np

from v33.common import ROOT, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import ah, read
from v116_view_intervention.common import checked as paired_starts
from v139_wrist_texture_filter.screen import BASE, PLAN, filtered


@lru_cache(maxsize=32)
def images(record_path, expected_sha, image_sha, wrist_sha):
    assert sha(record_path) == expected_sha
    with np.load(record_path, allow_pickle=False) as record:
        image, wrist = record['image'], record['wrist_image']
    assert ah(image) == image_sha and ah(wrist) == wrist_sha
    return (image, wrist), (filtered(image), filtered(wrist))


def retrieve(row):
    c = row['canonical']
    return images(row['obs'], row['obs_sha256'], c['image_sha256'], c['wrist_sha256'])


def error(first, second):
    return float(np.abs(first.astype(np.int16)-second.astype(np.int16)).mean())


def gradient(rgb):
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    return np.hypot(cv2.Sobel(grey, cv2.CV_64F, 1, 0), cv2.Sobel(grey, cv2.CV_64F, 0, 1))


def main():
    cv2.setNumThreads(1)
    p = read(PLAN)
    assert p['opencv'] == cv2.__version__ and all(sha(path) == value for path, value in p['source'].items())
    assert read(BASE / 'submission.json')['plan'] == p['identity_sha256']
    source = paired_starts()
    assert source['checkpoint_sha256'] == p['checkpoint'] and len(source['pairs']) == 120
    rows = []
    for pair in source['pairs']:
        assert pair['exact_physical_pair'] and not pair['unmatched_fields']
        first, second = [source['cases'][pair[field]] for field in ('clean_case_id', 'case_id')]
        assert all(first['canonical'][field] == second['canonical'][field]
                   for field in ('post_warmup_simulator_state_sha256', 'proprio_sha256', 'instruction'))
        clean, clean_filtered = retrieve(first)
        shifted, shifted_filtered = retrieve(second)
        for view, raw, filtered_clean, altered, filtered_shift in zip(
                ('external', 'wrist'), clean, clean_filtered, shifted, shifted_filtered, strict=True):
            natural_grad = gradient(raw)
            top = natural_grad >= np.percentile(natural_grad, 95)
            original = float(natural_grad[top].mean())
            assert original > 0
            rows.append(dict(case_id=pair['case_id'], category=pair['category'], view=view,
                             paired_RGB_MAE=error(raw, altered), paired_filtered_RGB_MAE=error(filtered_clean, filtered_shift),
                             clean_RGB_change=error(raw, filtered_clean),
                             clean_top_gradient_ratio=float(gradient(filtered_clean)[top].mean() / original)))
    metrics = {}
    for cat in sorted({row['category'] for row in rows}):
        metrics[cat] = {}
        for view in ('external', 'wrist'):
            group = [row for row in rows if row['category'] == cat and row['view'] == view]
            assert len(group) == 40
            med = {field:median(row[field] for row in group) for field in ('paired_RGB_MAE', 'paired_filtered_RGB_MAE',
                                                                         'clean_RGB_change', 'clean_top_gradient_ratio')}
            metrics[cat][view] = dict(pairs=40, lower_RGB_difference=sum(row['paired_filtered_RGB_MAE'] < row['paired_RGB_MAE'] for row in group),
                                      **med)
    out=BASE/'exposed_start_pixel_diagnostic.json'
    assert not out.exists()
    old = ROOT/'alignment/v116_view_intervention/plan.json'
    write(out, dict(utc=now(), diagnostic_only=True, not_used_for_policy_fit_or_admission=True,
                    screen_plan_sha256=sha(PLAN), source_sha256=sha(old), code_sha256=sha(__file__),
                    model_calls=0, new_updates=0, new_rollouts=0, metrics=metrics, rows=rows))
    print(metrics)


if __name__ == '__main__':
    main()
