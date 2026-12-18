#!/bin/bash
#SBATCH --job-name=cosmos-retrieval-breadth-report
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=alignment/research_week_20261204/scene_retrieval_alignment/breadth-report-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/alignment"
phase1/envs/models/bin/python -Bu -m research_week_20261204.scene_retrieval_alignment.full_panel report
phase1/envs/models/bin/python -Bu - <<'PY'
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.scene_retrieval_alignment.full_panel import HERE, read, sha

out = HERE/'full_panel_results'
receipt = out/'verified.json'
result = read(receipt)
assert len(result['rows']) == 140 and result['plus_training_inputs'] == 0
cases = out/'cases.csv'
assert sha(cases) == result['cases_sha256']
findings = ['# 双相机视觉检索的全开发清单评测', '',
            '同一套冻结视觉检索策略，原训练只使用 clean LIBERO-10。原生 v184 是同开局参照。40 个既有视觉检索开局已按哈希复用，100 个开局为此轮新增。所有开局均来自已暴露开发清单。']
for group, name in [('all', '全部 140 个开发开局'), ('new100', '本轮新增的 100 个开发开局'),
                    ('reused40', '条件一致的 40 个既有开发开局')]:
    findings.extend(['', f'## {name}', '', '| 扰动 | 原生 v184 | 视觉检索 | 赢 / 输 |',
                     '|---|---:|---:|---:|'])
    table = result['tables'][group]
    for cat, row in table.items():
        n = row['n']
        findings.append(f"| {cat} | {row['native']}/{n} | {row['retrieval']}/{n} | {len(row['gains'])} / {len(row['losses'])} |")
    clean, ood = table['Clean'], table['OOD']
    gap = (clean['retrieval']/clean['n'] - ood['retrieval']/ood['n'])*100
    findings.extend(['', f'视觉检索的 clean 与 OOD 成功率差为 {gap:.2f} 个百分点。'])
findings.extend(['', '[逐例结果](cases.csv) · [完整核验](verified.json)'])
(out/'findings.md').write_text('\n'.join(findings) + '\n')
files = dict(result['assets'])
files.update({str(receipt): sha(receipt), str(cases): sha(cases)})
publish(HERE, files, 'scene_retrieval_breadth_dec05', 'full_panel_shared_receipt.json')
PY
