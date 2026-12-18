"""Read back the observed translation error under matched rollout prefixes."""

from pathlib import Path
from statistics import median

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from . import development, physical, visual


HERE = Path(__file__).resolve().parent
ORACLE = HERE / 'physical_CPU_7602358'


def readback():
    result = read(HERE / 'development_verified.json')
    assert result['lock'] == sha(development.LOCK) and result['plus_training_inputs'] == 0
    assert result['new_scored_rollouts'] == 76 and result['independent_rollouts'] == 0
    physical_proof = read(ORACLE / 'verified.json')
    assert physical_proof['lock'] == sha(physical.PLAN) and physical_proof['policy_rollouts'] == 0
    plan = read(physical.PLAN)
    labels = {r['episode']: r for r in visual.clean_rows(read(Path(read(visual.LOCK)['label_proof'])))
              if r['split'] == 'train'}
    result_rows = {r['case']: r for r in result['rows']}
    measurements, skipped = [], []
    for cid, case in sorted(plan['cases'].items()):
        sample = result_rows[cid]
        prior, = ORACLE.glob(f'shard_*/{cid}_replay_states.npy')
        assert sha(prior) == physical_proof['sources'][str(prior)]
        trace = np.load(prior, allow_pickle=False)
        label = labels.get(case['donor'])
        arms = {}
        for key in ('pinch_proprio_xyz', 'pinch_visual_xyz'):
            run = sample['trial'][key]
            grasp = run['grasp']
            if (not grasp or not label or not grasp['changed_packets']
                or grasp['role'] != case['target'] or grasp['donor'] != case['donor']
                or grasp['begin'] != case['begin'] or label['frame'] != case['begin']):
                skipped.append(dict(case=cid, arm=key, reason='no_matched_activated_clean_donor'))
                continue
            record_path = Path(run['receipt'])
            action_path = record_path.with_name('actions.npy')
            record = read(record_path)
            assert record['assets']['actions.npy'] == sha(action_path)
            executed = np.load(action_path, allow_pickle=False)
            original = np.load(case['reference']['actions'], allow_pickle=False)
            np.testing.assert_array_equal(executed[:case['begin']], original[:case['begin']])
            oracle_translation = trace[case['begin'], 2:5] - np.asarray(label['object_position_m'])
            predicted = np.asarray(grasp['center_shift_m'])
            error = predicted - oracle_translation
            arms[key] = dict(success=run['success'], shift_m=predicted.tolist(), reference_shift_m=oracle_translation.tolist(),
                             error_m=error.tolist(), error_length_m=float(np.linalg.norm(error)),
                             depth_error_m=float(abs(error[2])), movement_m=float(np.linalg.norm(predicted)))
        measurements.append(dict(case=cid, role=case['target'], arms=arms))
    paired = [r for r in measurements if len(r['arms']) == 2]
    keys = ('pinch_proprio_xyz', 'pinch_visual_xyz')
    summary = {}
    if paired:
        summary = {a:{k:median(r['arms'][a][k] for r in paired)
                      for k in ('error_length_m','depth_error_m','movement_m')} for a in keys}
    write(HERE / 'translation_readback.json', dict(development=sha(HERE/'development_verified.json'),
       physical=sha(ORACLE/'verified.json'), paired_cases=len(paired), rows=measurements, skipped=skipped, medians=summary,
       policy_rollouts=0, plus_training_inputs=0, scope='Archived prefixes. True local body shift is an offline reference.'))
    print('Paired OOD approach translation readback', len(paired), summary, flush=True)


if __name__ == '__main__':
    readback()
