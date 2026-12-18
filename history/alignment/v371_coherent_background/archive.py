"""Diagnose fixed component gating on exposed archived observations."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from v363_shared_noise_flow.sensor_input_audit import observation

from . import fit


def main():
    read, sha = fit.atlas.read, fit.atlas.hash_file
    proof = read(fit.THRESHOLDS)
    assert proof['no_plus_inputs'] and proof['plan_sha256'] == sha(fit.PLAN)
    bank = fit.frozen_bank()
    with np.load(fit.robust.BASE / 'clean_external_atlas.npz', allow_pickle=False) as metadata:
        indices = {instruction: i for i, instruction in enumerate(metadata['instructions'].tolist())}
    assert len(indices) == len(bank) == 10
    archive = fit.BASE.parent / 'v184_query_free_wrist_policy/development'
    shards = sorted(archive.glob('verified_shard*.json'))
    refs = [r for p in shards for r in read(p)['rows']]
    assert len(refs) == 140
    clean = {(r['task_index'], r['init_state_id']): observation(r) for r in refs if r['suite'] == 'clean'}
    earlier = fit.robust.BASE / 'archived_pixel_comparison_20261122.json'
    reference = {r['case']: r['robust'] for r in read(earlier)['raw_cases'] if r['suite'] == 'plus'}
    output, groups = [], defaultdict(list)
    for r in refs:
        if r['suite'] != 'plus':
            continue
        task = r['task_index']
        ob, ref = observation(r), clean[task, r['init_state_id']]
        assert ob['instruction'] == ref['instruction']
        template_index = indices[ob['instruction']]
        a, c = ob['external'], ref['external'].astype(np.int16)
        proposed, mask = fit.atlas.project(a, *bank[template_index])
        kept = fit.gate(mask, proof['threshold_pixels'][str(template_index)])
        corrected = a.copy()
        corrected[kept] = proposed[kept]
        same = np.array_equal(ref['state'], ob['state'])
        err = [np.abs(x.astype(np.int16) - c).sum() for x in (a, proposed, corrected)]
        original, gated = (float(1 - x/err[0]) if err[0] and same else None for x in err[1:])
        key = r['case_id']
        if key in reference:
            assert reference[key]['pixels'] == int(mask.sum())
            np.testing.assert_allclose(reference[key]['fraction_recovered'], original, rtol=0, atol=1e-15)
        row = dict(case=key, category=r['category'], evaluation_task=task, atlas_task=template_index,
                   same_physics=bool(same), raw_pixels=int(mask.sum()), kept_pixels=int(kept.sum()),
                   full_mae_reduction=original, gated_mae_reduction=gated, image_sources={**ob['hashes'], **ref['hashes']})
        output.append(row)
        groups[r['category']].append(row)
    summary = {}
    for category, rows in groups.items():
        assert len(rows) == 40
        paired = [r for r in rows if r['full_mae_reduction'] is not None]
        summary[category] = dict(cases=len(rows), original_activation=sum(r['raw_pixels'] > 0 for r in rows),
            gated_activation=sum(r['kept_pixels'] > 0 for r in rows),
            mean_pixel_fraction_kept=sum(r['kept_pixels'] for r in rows)/max(1, sum(r['raw_pixels'] for r in rows)),
            median_full_recovery=median(r['full_mae_reduction'] for r in paired) if paired else None,
            median_gated_recovery=median(r['gated_mae_reduction'] for r in paired) if paired else None)
    files = [Path(__file__), earlier, fit.THRESHOLDS, *shards]
    fit.atlas.write_new(fit.BASE / 'archived_plus_support_20261122.json',
        dict(utc=fit.atlas.stamp(), thresholds_fixed_before_plus=True, indexed_by_instruction=True,
             evaluation_only=True, new_scored_rollouts=0, summary=summary, rows=output,
             source_sha256={str(p): sha(p) for p in files}))
    print(summary, flush=True)


if __name__ == '__main__':
    main()
