"""Fixed-clean-window inference diagnostics only; no learning or control rollout."""
import csv
import gc
import json
import os
from pathlib import Path
import traceback
import numpy as np
import torch
from v33.common import ROOT, SHARED, write, sha, digest, now, allocation
from v6.data import Windows
from v6.checkpoint import rng
from v34.verify_training import same_values
from v94_parallel_predictive_evaluation.inference import restore
from .observe import Observe

BASE = Path(__file__).resolve().parent


def plan():
    p = json.loads((BASE / 'plan.json').read_text())
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    for name, expected in p['sources'].items():
        assert sha(ROOT / name) == expected, name
    return p


def main():
    p = plan(); allocation()
    cpu = json.loads((BASE / 'CPU_verified.json').read_text())
    assert cpu['status'] == 'completed_CPU_known_BF16_quantization_and_hook_cleanup_fixture'
    out = BASE / ('GPU_' + os.environ['SLURM_JOB_ID']); out.mkdir(exist_ok=False)
    status = dict(status='running', GPU_job=os.environ['SLURM_JOB_ID'], utc=now(),
        plan_sha256=p['identity_sha256'], completed_windows=0, new_training_updates=0, new_rollouts=0)
    write(out / 'status.json', status)
    data = Windows('validation')
    actions, differences, records = [], [], []
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    try:
        for arm in p['arms']:
            runtime, contract, model = restore(out / arm, arm)
            assert runtime.teacher is None and not hasattr(runtime.model, 'state_heads')
            expert = runtime.model.action_model
            for index in p['validation_indices']:
                item = data.get(index)
                current = item['current']
                outputs = {}
                saved = rng()
                for condition, mode in [('native','native'), ('zero_states','zero_states'),
                                        ('zero_response','zero_response'), ('native_replay','native')]:
                    with Observe(expert, mode).installed() as capture:
                        value = runtime.predict_action(current, 7)
                    assert same_values(saved, rng()), (arm, index, condition, 'Unexpected RNG consumption')
                    assert value.shape == (8,7) and np.isfinite(value).all()
                    assert len(capture.records) == 32 and [r['reader'] for r in capture.records] == list(range(8)) * 4
                    assert expert.reader._states is None and expert.base._memories is None
                    outputs[condition] = value.copy()
                    for step, action in enumerate(value):
                        actions.append(dict(arm=arm, index=index, sample=item['key'], task_index=item['task_index'],
                            condition=condition, chunk_step=step, **{f'a{i}':float(v) for i,v in enumerate(action)}))
                    for call, record in enumerate(capture.records):
                        records.append(dict(arm=arm, index=index, sample=item['key'], condition=condition,
                                            sample_step=call // 8, **record))
                assert np.array_equal(outputs['native'], outputs['native_replay'])
                for condition in ('zero_states','zero_response'):
                    delta = outputs[condition] - outputs['native']
                    differences.append(dict(arm=arm, index=index, sample=item['key'], task_index=item['task_index'],
                        condition=condition, motion6_RMSE=float(np.sqrt(np.square(delta[:,:6]).mean())),
                        motion6_max_absolute_change=float(np.abs(delta[:,:6]).max()),
                        gripper_decision_changes=int(np.count_nonzero(delta[:,6])),
                        physical_chunks_exact=np.array_equal(outputs[condition], outputs['native'])))
                status['completed_windows'] += 1
                write(out / 'status.json', status)
            del expert, runtime
            gc.collect(); torch.cuda.empty_cache()
        plan()
        for name, values in [('actions.csv', actions), ('paired_action_differences.csv', differences),
                             ('layer_additions.csv', records)]:
            with (out / name).open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
        summary = []
        for arm in p['arms']:
            rows = [r for r in records if r['arm'] == arm and r['condition'] == 'native']
            elements = sum(r['elements'] for r in rows)
            summary.append(dict(arm=arm, native_additions=len(rows),
                BF16_addition_changed_fraction=sum(r['representably_changed_elements'] for r in rows)/elements,
                FP32_sum_of_cast_delta_changed_fraction=sum(r['FP32_sum_of_cast_delta_changed_elements'] for r in rows)/elements,
                mean_native_RMS=float(np.mean([r['native_RMS'] for r in rows])),
                mean_raw_branch_RMS=float(np.mean([r['raw_branch_RMS'] for r in rows])),
                mean_effective_added_RMS=float(np.mean([r['effective_added_RMS'] for r in rows]))))
        status.update(status='completed_fixed5000_clean_window_action_and_addition_diagnostic', utc=now(),
            summary=summary, expected_windows=len(p['arms'])*len(p['validation_indices']),
            native_replay_exact=True, original_precision_unchanged=True,
            limitation='Fixed clean validation observations only. Whole parallel branch interventions are not future-only removal and do not establish closed-loop benefit; zero-states changes input distribution.',
            files={name:sha(out/name) for name in ('actions.csv','paired_action_differences.csv','layer_additions.csv')})
        write(out / 'completed.json', status)
        print(json.dumps(summary), flush=True)
    except Exception:
        status.update(status='failed', error=traceback.format_exc()); raise
    finally:
        write(out / 'status.json', status)


if __name__ == '__main__':
    main()
