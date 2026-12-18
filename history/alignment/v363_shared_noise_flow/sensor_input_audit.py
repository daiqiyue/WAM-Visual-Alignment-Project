"""Compare archived clean and sensor-perturbed first observations on the fixed development cases."""

from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

import numpy as np


BASE = Path(__file__).resolve().parent
ALIGN = BASE.parent
FAMILIES = ('Motion blur', 'Gaussian blur', 'Zoom blur', 'Fog', 'Glass blur')


def read(path):
    return json.loads(path.read_bytes())


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def array_sha(array):
    return sha256(array.tobytes()).hexdigest()


def observation(row):
    metadata = Path(row['metadata'])
    source = metadata.parent
    assert file_sha(metadata) == row['metadata_sha256'] and read(metadata)['status'] == 'completed'
    guard = read(source / 'canonical_start_guard.json')
    canonical = Path(guard['canonical'])
    assert guard['passed'] and guard['actual'] == read(canonical)
    expected = guard['actual']
    path = source / 'first_current_before_guard.npz'
    with np.load(path, allow_pickle=False) as data:
        external, wrist, proprio = (data[name] for name in ('image', 'wrist_image', 'proprio'))
        for key, array in (('image_sha256', external), ('wrist_sha256', wrist), ('proprio_sha256', proprio)):
            assert array_sha(array) == expected[key]
        assert str(data['instruction'].item()) == expected['instruction']
    state = np.load(source / 'initial_sim_state.npy', allow_pickle=False)
    assert array_sha(state) == expected['post_warmup_simulator_state_sha256']
    assert external.shape == wrist.shape == (256, 256, 3)
    assert external.dtype == wrist.dtype == np.uint8
    return dict(external=external, wrist=wrist, proprio=proprio, state=state, instruction=expected['instruction'],
                hashes={str(path): file_sha(path), str(canonical): file_sha(canonical)})


def describe_image(a, b):
    clean, plus = a.astype(np.float32) / 255, b.astype(np.float32) / 255
    diff = plus - clean
    def gradients(image):
        return (np.abs(np.diff(image, axis=0)).mean() + np.abs(np.diff(image, axis=1)).mean()) / 2
    return dict(pixel_rmse=float(np.sqrt(np.mean(diff ** 2))), pixel_mae=float(np.abs(diff).mean()),
                edge_magnitude_ratio=float(gradients(plus) / gradients(clean)),
                exact=bool(np.array_equal(a, b)))


def main():
    results_path = ALIGN / 'v184_query_free_wrist_policy/development/summary.json'
    alternate_path = ALIGN / 'v119_wrist_change/paired_eval/20000/summary.json'
    wrapper = ALIGN / 'vendor/LIBERO-plus/libero/libero/envs/env_wrapper.py'
    local, alternate = (read(f) for f in (results_path, alternate_path))
    clean_policy = {r['case_id']: r for r in local['rows'] if r['arm'] == 'query_free_wrist_alignment'}
    donor = {r['case_id']: r for r in alternate['rows'] if r['arm'] == 'change_weighted_wrist'}
    assert len(clean_policy) == len(donor) == 140
    cache, rows, inputs = {}, [], {}
    for case, run in clean_policy.items():
        alternate_run = donor[case]
        assert all(run[key] == alternate_run[key] for key in ('case_id', 'category', 'suite', 'task_index',
                        'perturbation', 'policy_seed', 'init_state_id', 'protocol_sha256'))
        if run['category'] != 'Sensor Noise':
            continue
        match = re.search(r'_view_0_0_100_0_0_initstate_0_noise_(\d+)$', run['perturbation'])
        assert match is not None
        noise = int(match[1])
        assert 1 <= noise <= 50
        clean_case = f"clean_t{run['task_index']:02d}_i{run['init_state_id']:02d}"
        if clean_case not in cache:
            cache[clean_case] = observation(clean_policy[clean_case])
        original, shifted = cache[clean_case], observation(run)
        assert original['instruction'] == shifted['instruction']
        inputs.update(original['hashes'])
        inputs.update(shifted['hashes'])
        rows.append(dict(case=case, clean_case=clean_case, task=run['task_index'], noise_id=noise,
                         family=FAMILIES[(noise - 1) // 10], severity=((noise - 1) % 10) + 1,
                         v184_success=run['success'], v119_success=alternate_run['success'],
                         exact_proprio=bool(np.array_equal(original['proprio'], shifted['proprio'])),
                         exact_physics=bool(np.array_equal(original['state'], shifted['state'])),
                         external=describe_image(original['external'], shifted['external']),
                         wrist=describe_image(original['wrist'], shifted['wrist'])))
    assert len(rows) == 40 and len(cache) == 20
    groups = defaultdict(list)
    for row in rows:
        groups[row['family']].append(row)
    summary = {name: dict(cases=len(group), task_count=len({r['task'] for r in group}),
                          v184_successes=sum(r['v184_success'] for r in group),
                          v119_successes=sum(r['v119_success'] for r in group),
                          external_rmse_median=median(r['external']['pixel_rmse'] for r in group),
                          external_edge_ratio_median=median(r['external']['edge_magnitude_ratio'] for r in group),
                          wrist_exact=sum(r['wrist']['exact'] for r in group)) for name, group in sorted(groups.items())}
    scope = ('One archived initial observation per case. Noise versus clean is paired before execution. '
             'Closed-loop score strata mix tasks and severities and support descriptive diagnostics only.')
    result = dict(utc=datetime.now(timezone.utc).isoformat(), scope=scope, cases=40, clean_starts=20,
                  exact_physics=sum(r['exact_physics'] for r in rows), exact_proprio=sum(r['exact_proprio'] for r in rows),
                  exact_wrist=sum(r['wrist']['exact'] for r in rows), exact_external=sum(r['external']['exact'] for r in rows),
                  original_closed_loop_scores_only=True, new_optimizer_updates=0, new_scored_rollouts=0,
                  summary=summary, rows=rows, sources={str(f): file_sha(f) for f in (results_path, alternate_path, wrapper)},
                  audited_inputs=inputs)
    with (BASE / 'archived_sensor_inputs_20261122.json').open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print({k: v for k, v in result.items() if k.startswith('exact_') or k == 'summary'})


if __name__ == '__main__':
    main()
