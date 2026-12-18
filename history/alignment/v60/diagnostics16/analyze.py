"""CPU checkpoint differences between all three completed matched16 runs."""
import json
import os
from pathlib import Path
import subprocess
import torch
from v33.common import ROOT, digest, now, sha, write

BASE = Path(__file__).resolve().parent


def group(name):
    if name.startswith('action_model.'):
        return 'action_and_readers'
    if name.startswith('alignment_projector.'):
        return 'loss_only_projector'
    assert 'lora_' in name, name
    return 'video_LoRA'


def main():
    torch.set_num_threads(1)
    plan = json.loads((BASE / 'plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    arms = ['point_control', 'uniform_attention', 'kinematic_attention']
    results, checkpoints, logs = {}, {}, {}
    ids = set()
    for arm in arms:
        path = ROOT / f'alignment/v60/{arm}_smoke16_verified.json'
        proof = json.loads(path.read_text())
        assert proof['status'] == 'completed' and proof['updates'] == 16
        ids.update([str(proof['GPU_job']), str(proof['CPU_job'])])
        assert sha(proof['checkpoint']) == proof['checkpoint_sha256']
        checkpoints[arm] = torch.load(proof['checkpoint'], map_location='cpu', weights_only=False)['parameters']
        assert len(checkpoints[arm]) == 340
        folder = ROOT / f'alignment/v60/outputs/{arm}_smoke16_attempt0/warm_theia/seed0'
        logs[arm] = [json.loads(line) for line in (folder / 'updates.jsonl').read_text().splitlines()]
        assert len(logs[arm]) == 16
        results[arm] = dict(allocated_GPU_seconds=proof['allocated_GPU_seconds'],
                           checkpoint_sha256=proof['checkpoint_sha256'],
                           first_update_diagnostics=logs[arm][0]['diagnostics'],
                           validation16={k: v for k, v in json.loads((folder / 'validation_00016.json').read_text()).items() if k != 'samples'})
    raw = subprocess.check_output(['sacct', '-j', ','.join(sorted(ids)), '-n', '-P',
                                   '--format=JobIDRaw,State,ExitCode'], text=True, timeout=45)
    states = {p[0]: p[1:3] for line in raw.splitlines() if (p := line.split('|'))[0] in ids}
    assert set(states) == ids and all(value == ['COMPLETED', '0:0'] for value in states.values())
    baseline = checkpoints['point_control']
    comparisons = {}
    for arm in arms[1:]:
        other = checkpoints[arm]
        assert set(baseline) == set(other)
        assert [row['sample'] for row in logs[arm]] == [row['sample'] for row in logs['point_control']]
        values = {name: dict(squared_L2=0., changed_elements=0, total_elements=0, changed_tensors=0,
                            total_tensors=0, max_abs=0.) for name in ['action_and_readers', 'video_LoRA', 'loss_only_projector']}
        for name, left in baseline.items():
            right = other[name]
            assert left.shape == right.shape and left.dtype == right.dtype
            delta = left.double() - right.double()
            bucket = values[group(name)]
            changed = int((left != right).sum())
            bucket['squared_L2'] += float(delta.square().sum())
            bucket['changed_elements'] += changed
            bucket['total_elements'] += left.numel()
            bucket['changed_tensors'] += int(changed > 0)
            bucket['total_tensors'] += 1
            bucket['max_abs'] = max(bucket['max_abs'], float(delta.abs().max()))
        for value in values.values():
            value['L2'] = value.pop('squared_L2') ** .5
        comparisons[arm + '_versus_point_control'] = values
    value = dict(status='completed_CPU_matched16_checkpoint_diagnosis', utc=now(),
                 CPU_job=os.environ['SLURM_JOB_ID'], CPU_step=os.environ.get('SLURM_STEP_ID'),
                 execution_mode='read-only srun step sharing thisprojects existingCPUallocation; no newbatchjobslot orGPU',
                 plan_sha256=plan['identity_sha256'],
                 arms=results, parameter_comparisons=comparisons, completed_scheduler_states=states,
                 total_allocated_qualification_GPU_seconds=sum(v['allocated_GPU_seconds'] for v in results.values()),
                 same16_clean_samples=True, additional_GPU_compute=0, new_rollouts=0,
                 main_training_admitted=False,
                 interpretation='Nonzero policy updates establish the auxiliary signal is not confined to a discarded projector; they do not prove attention-target fitting or control gain. All checkpoints and adverse16validation numbers retained.')
    assert not (BASE / 'result.json').exists()
    write(BASE / 'result.json', value)
    write(BASE / 'completed.json', dict(status='completed', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
          result_sha256=sha(BASE / 'result.json')))
    print(json.dumps(dict(status=value['status'], parameter_comparisons=comparisons)))


if __name__ == '__main__':
    main()
