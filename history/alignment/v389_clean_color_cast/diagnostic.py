"""Measure the locked operator on archived starts. No result changes calibration."""

from collections import defaultdict

import numpy as np

from v33.common import now, sha, write
from v386_clean_sensor_calibration.initial_diagnostic import ANCHOR, observation
from . import filter, screen


def run():
    bank = screen.train_atlas()
    paths = [ANCHOR / f'verified_shard{i}.json' for i in range(7)]
    records = [row for p in paths for row in screen.read(p)['rows']]
    assert len(records) == len({r['case_id'] for r in records}) == 140
    clean = {(r['task_index'], r['init_state_id']): observation(r) for r in records if r['suite'] == 'clean'}
    assert len(clean) == 20
    groups = defaultdict(list)
    for row in records:
        key = row['task_index'], row['init_state_id']
        image, text, guard, evidence = clean[key] if row['suite'] == 'clean' else observation(row)
        target, _, clean_guard, reference = clean[key]
        assert all(guard[k] == clean_guard[k] for k in ('post_warmup_simulator_state_sha256', 'proprio_sha256', 'instruction'))
        corrected, trace = filter.correct(image, *bank[text])
        assert np.array_equal(image.sum(-1), corrected.sum(-1))
        target_chroma = filter.chroma(target.astype(np.float32))
        errors = [float(np.sqrt(np.mean((filter.chroma(x.astype(np.float32)) - target_chroma)**2)))
                  for x in (image, corrected)]
        groups[row['category']].append(dict(case=row['case_id'], trace=trace, original_chroma_rmse=errors[0],
                                            corrected_chroma_rmse=errors[1], source=evidence, clean_source=reference))
    totals = {category: dict(cases=len(rows), edited=sum(r['trace']['pixels'] > 0 for r in rows),
                  closer=sum(r['corrected_chroma_rmse'] < r['original_chroma_rmse'] for r in rows),
                  median_chroma_rmse=[float(np.median([r[k] for r in rows])) for k in
                                      ('original_chroma_rmse', 'corrected_chroma_rmse')])
              for category, rows in groups.items()}
    output = screen.BASE / 'initial_diagnostic.json'
    assert not output.exists()
    write(output, dict(utc=now(), scope='fixed archived starts, diagnostic only', fit=sha(screen.artifact()),
                       sources={str(p): sha(p) for p in paths}, summary=totals, rows=dict(groups)))
    print(totals, flush=True)


if __name__ == '__main__':
    run()
