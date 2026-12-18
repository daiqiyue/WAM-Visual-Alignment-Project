"""Verify the common 5,000-update milestone using completed saved states."""
import json
from pathlib import Path
import torch

from v6.checkpoint import source_identity
from v6.data import Windows
from .common import BASE, ROOT, load_plan, now, sha, write
from .execution import output_path, read_status, segment_rows
from .verify_training import ARMS, complete_lines, same_values


def main():
    plan = load_plan('training_plan.json')
    destination = BASE / 'all_5000_milestone.json'
    assert not destination.exists(), 'Completed milestone already exists'
    for arm in ARMS:
        status = read_status(output_path(arm, 5000) / 'status.json')
        assert status['status'] == 'completed' and status['updates_completed'] == 5000, (arm, status)
    torch.set_num_threads(1)
    data = Windows('train')
    expected_specs = [data.spec(index) for index in range(5000)]
    expected_samples = [f"episode{spec['episode_index']}:frame{spec['frame']}" for spec in expected_specs]
    expected_episodes = {spec['episode_index'] for spec in expected_specs}
    assert len(expected_episodes) == 308 and len(set(expected_samples)) == 4877
    validation = Windows('validation')
    assert not expected_episodes & {item['episode_index'] for item in validation.episodes}
    expected_validation = [f"episode{spec['episode_index']}:frame{spec['frame']}"
                           for spec in [validation.spec(index) for index in range(142)]]
    results = {}
    for arm in ARMS:
        out = output_path(arm, 5000)
        status = read_status(out / 'status.json')
        assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
        assert status['inference_test']['exact_repeat'] and status['inference_test']['shape'] == [8, 7]
        assert json.loads((out / 'all_loss_restore.json').read_text())['passed']
        rows = [] if arm == 'weighted' else complete_lines(plan['historical_training_logs'][arm])
        rows.extend(segment_rows(arm, 5000))
        assert [row['step'] for row in rows] == list(range(1, 5001))
        assert [row['sample'] for row in rows] == expected_samples
        assert [row['episode_index'] for row in rows] == [spec['episode_index'] for spec in expected_specs]
        checkpoint = out / 'step_05000_locked.pt'
        selected = torch.load(checkpoint, map_location='cpu', weights_only=False)
        latest = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
        assert selected['step'] == latest['step'] == 5000
        assert selected['sources'] == source_identity()
        assert selected['initialization'] == json.loads((out / 'initialization.json').read_text())
        for key in ['parameters', 'optimizer', 'rng', 'coverage', 'initialization', 'sources']:
            assert same_values(selected[key], latest[key]), (arm, key)
        assert all(torch.isfinite(value).all() for value in selected['parameters'].values())
        assert set(selected['coverage']['episodes']) == expected_episodes
        assert set(selected['coverage']['windows']) == set(expected_samples)
        measured = json.loads((out / 'validation_05000.json').read_text())
        assert measured['windows'] == 142 and measured['episodes'] == 71
        assert [row['sample'] for row in measured['samples']] == expected_validation
        metrics = {key: value for key, value in measured.items() if key != 'samples'}
        common_initialization = {key: selected['initialization'][key] for key in ['C0', 'initial_action_and_bridge_sha256']}
        if results:
            assert common_initialization == results['baseline']['common_initialization']
        results[arm] = dict(optimizer_updates=5000, train_episodes=308, distinct_training_windows=4877,
            exact_common_sampler=True, selected_equals_restore_tested_latest=True,
            checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
            common_initialization=common_initialization, validation=metrics,
            resume_test=status['resume_test'], native_inference_repeat=status['inference_test']['exact_repeat'],
            completed_job=status['job_id'], ood_at_this_checkpoint='not run',
            evidence={str(path): sha(path) for path in [out/'status.json', out/'coverage.json',
                out/'validation_05000.json', out/'all_loss_restore.json']})
        del selected, latest
        print(arm, metrics, flush=True)
    record = dict(status='completed', utc=now(), plan_sha256=plan['identity_sha256'],
        script_sha256=sha(Path(__file__)), arms=results, next_prelocked_endpoint=20000,
        new_rollouts_in_this_check=0, training_scope='clean LIBERO-10 only',
        validation_scope='same 71 held-out episodes, 142 windows',
        initialization_history='Released C0 saw libero_all')
    write(destination, record)
    document = ['# 六个分支的共同 5,000 步结果', '', f'核验时间为 {record["utc"]}。', '',
        '六个分支均完成 5,000 次优化器更新。所有分支覆盖相同的 308 个 clean LIBERO-10 训练 episodes、4,877 个不同窗口，逐步采样次序一致。独立的 71 个验证 episodes 包含 142 个固定窗口。', '',
        '本次 CPU 核验逐项比较锁定 checkpoint 与经过恢复测试的 latest 参数、优化器、RNG 和数据覆盖。六者全部相同，参数均为有限值，原生 8×7 动作输出的重复推理检查通过。', '',
        '| 设置 | 动作 FM 验证 loss | Theia patch 验证 loss | 额外辅助验证 loss |', '|---|---|---|---|']
    labels = dict(baseline='无对齐', patch='Theia patch', relation='关系蒸馏', cross_view='跨视角', temporal_stage='时间阶段', weighted='动作敏感度加权 Theia')
    for arm, result in results.items():
        measured = result['validation']
        fields = [f'{measured[key]:.6f}' if key in measured else 'unavailable'
                  for key in ['mean_action_loss', 'mean_alignment_loss', 'mean_auxiliary_loss']]
        document.append('| ' + ' | '.join([labels[arm], *fields]) + ' |')
    document += ['', '额外辅助目标具有各自的量纲。加权 Theia 的共同验证读出使用均匀 patch loss，优化所用加权损失另见训练曲线。', '',
        '当前结果用于检查训练和验证目标。固定 20,000 步端点继续训练，新的 LIBERO-Plus 成功率待该端点的直接闭环评测。发布 C0 曾见过 libero_all，本轮后训练只使用 clean LIBERO-10。', '',
        f'[逐项证据]({ROOT}/alignment/v34/all_5000_milestone.json) · [实时进度]({ROOT}/alignment/v34/STATUS.md) · [完整学习曲线]({ROOT}/alignment/v34/learning_progress.md)', '']
    (BASE / 'all_5000_milestone.md').write_text('\n'.join(document))


if __name__ == '__main__':
    main()
