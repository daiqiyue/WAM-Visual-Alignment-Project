"""Read existing v6 evidence; no new model construction, update or rollout."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

import torch

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(2)
    plan = read(BASE / 'inputs.json')
    for path, expected in plan['inputs'].items():
        assert sha(ROOT / path) == expected, path
    out = BASE / ('CPU_' + os.environ['SLURM_JOB_ID'])
    out.mkdir()
    history = read(ROOT / 'alignment/v6/evidence/adequacy_progress.json')
    model = history['control_status']['contract']['model']
    checkpoint = Path(model['shared_checkpoint'])
    actual_sha = sha(checkpoint)
    assert actual_sha == model['sha256'] == plan['checkpoint_sha256']
    state = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    initialization = state['initialization']
    assert state['step'] == 5000
    assert initialization['action_initialization'] == 'fresh native constructor; no released action weights retained'
    assert initialization['action_parameters'] == initialization['action_trainable_parameters'] == 167287560
    assert initialization['video_layers_zero_based'] == [0, 4, 8, 12, 15, 19, 23, 27]
    groups = defaultdict(int)
    inventory = []
    for name, value in state['parameters'].items():
        group = 'action_native' if name.startswith('action_model.native.') else (
            'action_bridge' if name.startswith('action_model.bridge.') else 'other')
        groups[group] += value.numel()
        inventory.append(dict(name=name, shape=list(value.shape), dtype=str(value.dtype),
                              numel=value.numel(), group=group))
    native_core = sum(v.numel() for n, v in state['parameters'].items()
                      if n.startswith('action_model.native.model.'))
    assert native_core == 151922176
    assert groups['action_native'] + groups['action_bridge'] == 167287560
    assert state['optimizer']['state'] and state['rng']
    assert history['training_status']['updates_completed'] == 5000
    assert history['training_status']['resume_test']['passed']
    assert history['training_status']['inference_test']['exact_repeat']
    accounting = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j',
        '6843048,6845044,6854248', '-o', 'JobIDRaw,State,ExitCode,ElapsedRaw'], text=True)
    accounting_rows = [line.strip().split('|') for line in accounting.splitlines() if line.strip()]
    assert {v[0] for v in accounting_rows} == {'6843048', '6845044', '6854248'}
    for line in accounting.splitlines():
        if line.strip():
            fields = line.strip().split('|')
            assert fields[1:3] == ['COMPLETED', '0:0'], fields
    rows = []
    for entry in history['control_status']['results']:
        path = Path(entry['metadata'])
        trial = read(path)
        assert trial['status'] == 'completed' and trial['job_id'] == '6845044'
        assert trial['checkpoint_sha256'] == actual_sha
        assert trial['success'] is False and trial['steps'] == 520
        assert trial['reset_and_all_chunk_seeds_verified']
        rows.append(dict(case_id=entry['case_id'], success=trial['success'],
                         steps=trial['steps'], metadata=str(path), sha256=sha(path),
                         termination_reason=trial['termination_reason']))
    assert len(rows) == 4 and history['control_successes'] == 0
    drift = []
    for name, expected in state['sources'].items():
        path = ROOT / 'alignment/v6' / name
        actual = sha(path)
        if actual != expected:
            drift.append(dict(path=str(path), saved=expected, current=actual))
    result = dict(cpu_job=os.environ['SLURM_JOB_ID'], utc=datetime.now(timezone.utc).isoformat(),
        status='completed_read_only_historical_evidence_audit', checkpoint=str(checkpoint),
        checkpoint_sha256=actual_sha, checkpoint_bytes=checkpoint.stat().st_size,
        actual_parameter_groups=dict(groups), inventory=inventory,
        actual_complete_action_and_bridge_parameters=167287560,
        original_action_DiT_core_parameters=native_core, original_whole_action_module_parameters=groups['action_native'], training_updates=5000,
        clean_development_successes=0, clean_development_cases=4,
        clean_scope='Four of ten tasks, original exposed v6 development protocol; not the current20 clean cases',
        OOD_at_5000='not run in this evidence; do not turn missing OOD into zero successes',
        optimizer_and_rng_present=True, original_GPU_restore_test_passed=True,
        current_source_drift=drift, original_sacct=accounting, rows=rows,
        inputs=plan, new_GPU_calls=0, new_optimizer_updates=0, new_rollouts=0,
        old_files_modified=0, new_shared_asset_bytes=0)
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    (out / 'findings.md').write_text('''# 完整随机动作头：旧v6证据补充

v6确实从随机初始化训练了完整原生动作模块（含151,922,176参数的DiT主干、action/state encoders、decoder与位置embedding）和共享多层bridge，合计167,287,560个动作侧可训练参数。基线已完成5000步；不是只有后来v111的654万参数小头。

本CPU只读核对了原checkpoint完整SHA、实际参数表、optimizer/RNG存在、原GPU保存恢复记录、Slurm真实终态和逐例metadata。原checkpoint约2.0495GB，不是当前816万参数检查点约91MB；不能将后者的压缩率当作完整头的实测大小。

原5000步基线在当时四任务clean开发子集为0/4，均真实520步失败，原reset/RNG核验记录存在。这不是当前20条clean，也没有本组5000步的完整Plus成绩。500步的Theia/DINOv2试验、64步S-VAM兼容检查、后来20k小头，以及本轮原生预训练动作头Q/V-LoRA试验，必须分别描述。

因此，准确的未完成项是“尚无控制能力充分、完整配对的随机动作头视觉对齐对比”，不能写成“从未训练完整动作头”。旧失败不能证明完整头路线不可能，也不是现在不经验证就再次训练的依据。本次没有构造新模型、训练、评测或覆盖旧文件；当前固定0.01实验保持不变。

来源与逐例哈希见[summary.json](summary.json)。旧协议结果不混入本轮140条表格。
''')
    pointer = dict(cpu_job=os.environ['SLURM_JOB_ID'], path=str(out),
                   summary_sha256=sha(out / 'summary.json'))
    (BASE / 'LATEST.json').write_text(json.dumps(pointer, indent=2) + '\n')
    print(json.dumps(pointer), flush=True)


if __name__ == '__main__':
    main()
