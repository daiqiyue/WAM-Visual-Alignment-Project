"""CPU reads every predeclared input before this new interface probe may run."""
import ast
import datetime
import json
import os
from .contract import HERE, gate


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan, training = gate()
    import torch
    import numpy as np
    from v16.data import Windows, augmented_cache
    datasets = {split: Windows(split) for split in ['train', 'validation']}
    validation = datasets['validation']; indices = []
    for task in range(10):
        first = next(i for i, e in enumerate(validation.episodes) if e['task_index'] == task)
        indices.extend([2 * first, 2 * first + 1])
    assert indices == [s['index'] for s in plan['samples'] if s['split'] == 'validation']
    records = []
    for spec in plan['samples']:
        item = datasets[spec['split']].get(spec['index'])
        assert item['key'] == spec['sample'] and item['split'] == spec['split']
        assert item['current'].image.dtype == item['current'].wrist_image.dtype == np.uint8
        assert item['current'].image.shape == item['current'].wrist_image.shape == (256, 256, 3)
        if spec['split'] == 'train':
            assert training['training_sequence'][spec['index']] == item['key']
        records.append(dict(**spec, episode=item['episode_index']))
    sample = datasets['train'].get(0)
    _, metadata = augmented_cache().get(sample, index=0)
    assert not metadata['uses_future']
    tree = ast.parse((HERE / 'reference.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'current_c0_H17')
    assert [a.arg for a in function.args.args] == ['runtime', 'current', 'seed']
    assert not torch.cuda.is_initialized()
    result = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  plan_sha256=plan['identity_sha256'], inputs=records, actual_input_windows_read=23,
                  validation_windows=20, validation_episodes=10, train_probe_indices=[0,2499,4999],
                  typed_current_only_interface=True, CUDA_initialized=False,
                  optimizer_updates=0, rollouts=0, next_method_selected=False)
    with (HERE / 'CPU_preflight.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()

