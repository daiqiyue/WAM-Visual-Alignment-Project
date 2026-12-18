"""Read the predeclared1000 update checkpoint/validation, without retraining."""
import datetime
import hashlib
import json
from pathlib import Path
import statistics
import time
from v11.launch import gate

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    monitor = read(BASE / 'monitoring/protocol1000.json')
    assert monitor['step'] == 1000 and monitor['final_endpoint'] == 2000
    for path, expected in monitor['source_sha256'].items(): assert sha(ROOT / path) == expected, path
    config = gate('full')
    out = BASE / 'outputs' / config['labels']['full'] / 'teacher_anchored/seed0'
    checkpoint = out / 'step_01000_locked.pt'; validation = out / 'validation_01000.json'
    deadline = time.monotonic() + 240
    while not (checkpoint.exists() and validation.exists()):
        assert time.monotonic() < deadline, 'Fixed1000 files not ready in CPU observation window; do not invent values or restart training'
        state = read(out / 'status.json')
        assert state['status'] in ['running', 'completed'], state
        time.sleep(15)
    measured = read(validation)
    assert measured['windows'] == 20 and measured['episodes'] == 10
    records = [json.loads(s) for s in (out / 'updates.jsonl').read_bytes().splitlines(keepends=True) if s.endswith(b'\n')]
    assert [r['step'] for r in records] == list(range(1, len(records)+1)) and len(records) >= 1000
    reference = [json.loads(s) for s in (ROOT / config['control_reference']['updates']).read_text().splitlines()]
    assert all(a[k] == b[k] for a, b in zip(records[:1000], reference[:1000]) for k in ['sample', 'task_index', 'episode_index'])
    import torch
    assert not torch.cuda.is_initialized()
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert payload['step'] == 1000 and payload['initialization'] == read(out / 'initialization.json')
    assert all(torch.isfinite(value).all() for value in payload['parameters'].values())
    assert not torch.cuda.is_initialized()
    comparisons = []
    for mode in ['augmentation_only', 'memory_consistency']:
        path = ROOT / 'alignment/v8/outputs/full_data2000_attempt0' / mode / 'seed0/validation_01000.json'
        control = read(path)
        assert [r['sample'] for r in control['samples']] == [r['sample'] for r in measured['samples']]
        for metric in ['action_loss', 'augmented_action_loss']:
            delta = [a[metric] - b[metric] for a, b in zip(measured['samples'], control['samples'])]
            episodes = sorted({r['sample'].split(':')[0] for r in measured['samples']})
            per_episode = {ep: statistics.mean(d for d, row in zip(delta, measured['samples'])
                if row['sample'].split(':')[0] == ep) for ep in episodes}
            comparisons.append(dict(control=mode, metric=metric, new_mean=measured['mean_' + metric],
                control_mean=control['mean_' + metric],
                relative_change_percent=100*(measured['mean_' + metric]/control['mean_' + metric] - 1),
                windows_lower=sum(d < 0 for d in delta), episodes_lower=sum(d < 0 for d in per_episode.values()),
                per_episode_delta=per_episode, source=str(path), source_sha256=sha(path)))
    from v11.evaluation import learning
    learning.main()
    proof = dict(status='actual_fixed1000_CPU_checkpoint_and_validation_readout',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        step=1000, model_training_state=read(out/'status.json')['status'], final_endpoint_remains=2000,
        committed_updates_when_read=len(records), unique_training_episodes_first1000=len({r['episode_index'] for r in records[:1000]}),
        unique_windows_first1000=len({r['sample'] for r in records[:1000]}),
        checkpoint_sha256=sha(checkpoint), finite_trainable_parameters=True, CUDA_initialized=False,
        checkpoint=str(checkpoint.resolve()), measured_validation=measured, comparisons=comparisons,
        new_control_success_rate=None, checkpoint_selection_from_this_readout=False,
        validation_sha256=sha(validation), training_plan_sha256=config['identity_sha256'],
        monitor_source_sha256=sha(__file__))
    (BASE / 'evidence/paired_validation1000.json').write_text(json.dumps(proof, indent=2)+'\n')
    lines = ['# 固定1000步验证：CPU补充读出', '',
        '这不是闭环成功率。维持原定2000步终点，不按中期结果挑checkpoint或自动延长训练。', '',
        '|同预算1000步参考|指标|新分支|参考|相对变化|改善窗口/20|改善episode/10|', '|---|---|---:|---:|---:|---:|---:|']
    for r in comparisons:
        lines.append(f"|{r['control']}|{r['metric']}|{r['new_mean']:.8f}|{r['control_mean']:.8f}|{r['relative_change_percent']:+.2f}%|{r['windows_lower']}|{r['episodes_lower']}|")
    lines += ['', f"增强H17对齐clean Theia的验证1−cosine：{measured['mean_alignment_loss']:.8f}；clean读出：{measured['mean_clean_alignment_loss']:.8f}。不与自一致性MSE横向排名。", '',
        '固定20窗口/10个posttraining独立验证episodes；C0见过libero_all，不是相对于预训练未见episode的证明。先1000次实际采样顺序与原同增强控制精确一致；保留权重已CPU检查step/初始化/参数有限性。训练恢复/正式终态检查仍由2000步门控执行。',
        '曲线与完整原始点：[learning_progress.md](evaluation/learning_progress.md)。当前尚无新clean/OOD成功率，不从loss推断鲁棒性。']
    (BASE / 'paired1000_findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=proof['status'], checkpoint_step=1000, new_success_rate=None, comparisons=comparisons)))


if __name__ == '__main__': main()
