"""Repeat the small CPU camera comparison using instruction-matched references."""

from pathlib import Path

import numpy as np

from v450_reset_camera_geometry import probe as camera
from .audit import ROOT, read, sha, write


def run():
    mapping_file = ROOT/'task_identity.json'
    mapping = read(mapping_file)
    p = read(camera.PLAN)
    original = camera.ROOT/'completed.json'
    observed = read(original)
    assert observed['plan_sha256'] == sha(camera.PLAN)
    banks = {}
    for k in range(10):
        frames = []
        for row in p['train']:
            if row['task'] == k:
                for view in camera.VIEWS:
                    path = camera.path_for(p['repo'], row['episode'], view)
                    assert sha(path) == p['sources'][str(path)]
                frames.append(camera.frames(p['repo'],row['episode']))
        banks[k] = [camera.profile([m[v] for m in frames]) for v in range(2)]
    rows = []
    for row in p['simulator']:
        identity = mapping['cases'][row['case']]
        assert row['task'] == identity['benchmark_task']
        ref = identity['reference_task']
        path = Path(row['observation'])
        assert sha(path) == p['sources'][str(path)]
        with np.load(path, allow_pickle=False) as data:
            assert str(data['instruction'].item()) == mapping['benchmark_to_training'][str(row['task'])]['instruction']
            pair = tuple(data[v] for v in camera.VIEWS)
        vals = {view: camera.metrics(pair[i], pair[1-i], banks[ref][i]) for i,view in enumerate(camera.VIEWS)}
        rows.append(dict(case=row['case'], benchmark_task=row['task'], reference_task=ref, views=vals))
    assert len(rows) == 20
    out = dict(sources={str(f):sha(f) for f in (Path(__file__),mapping_file,camera.PLAN, original, Path(camera.__file__))},
               original_held=observed['summaries']['original_held'],
               previous_wrong_reference=observed['summaries']['simulator_clean'],
               correct_reference=camera.report(rows), cases=rows, model_updates=0, new_rollouts=0)
    write(ROOT/'camera_corrected.json',out)
    print('TASK_MATCHED_CAMERA_COMPARISON',out['correct_reference'],flush=True)


if __name__ == '__main__':
    run()
