"""Read only independently verified20k endpoints; keep all paired validation episodes."""
import collections
import json
import statistics
import subprocess
from pathlib import Path
from v33.common import ROOT, now, sha, write

BASE = ROOT / 'alignment/v39'
ARMS = ['semantic_control', 'semantic_theia']
proofs = {}; values = {}; paths = {}; hashes = {}
for arm in ARMS:
    proofpath = BASE / f'{arm}_20000_continuation_verified.json'
    proof = json.loads(proofpath.read_text())
    assert proof['status'] == 'completed' and proof['target'] == 20000
    assert all(proof[key] for key in ['parameters_optimizer_RNG_exact','native_sampler_exact','teacher_absent_from_action_input','projector_retained','source_validation_exact'])
    ids = [str(proof['training_job']),str(proof['CPU_job'])]
    raw = subprocess.check_output(['sacct','-j',','.join(ids),'-n','-P','--format=JobIDRaw,State,ExitCode'],text=True,timeout=45)
    states = {p[0]:p[1:3] for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert set(states) == set(ids) and all(v == ['COMPLETED','0:0'] for v in states.values()),raw
    path = Path(proof['checkpoint']).parent / 'validation_20000.json'
    value = json.loads(path.read_text());assert value['windows'] == 142 and value['episodes'] == 71
    paths[arm] = str(path.relative_to(ROOT));proofs[arm] = proof;values[arm] = value
    for p in [proofpath,path]:hashes[str(p.relative_to(ROOT))]=sha(p)
control,theia = [values[a] for a in ARMS]
assert [v['sample'] for v in control['samples']] == [v['sample'] for v in theia['samples']]
episodes=collections.defaultdict(lambda: collections.defaultdict(list))
for i,row in enumerate(control['samples']):
    other=theia['samples'][i];assert row['task_index']==other['task_index']
    ep=int(row['sample'].split(':')[0].replace('episode',''))
    episodes[ep]['control'].append(row['action_loss']);episodes[ep]['theia'].append(other['action_loss'])
paired=[dict(episode=ep,control=statistics.mean(v['control']),theia=statistics.mean(v['theia'])) for ep,v in sorted(episodes.items())]
assert len(paired)==71
progress={}
for arm in ARMS:
    points=proofs[arm]['validation_points'];first=points[0];last=points[-1]
    assert first['step']==15000 and last['step']==20000
    progress[arm]=dict(points=points,own15000_to20000_relative=last['action_FM']/first['action_FM']-1,
        last1000_relative=last['action_FM']/points[-2]['action_FM']-1)
result=dict(status='completed_independent_CPU_verified_endpoints',utc=now(),control_action_FM=control['mean_action_loss'],
    Theia_action_FM=theia['mean_action_loss'],relative_action_FM_change=theia['mean_action_loss']/control['mean_action_loss']-1,
    Theia_alignment_cosine_loss=theia['mean_alignment_loss'],validation_episodes=71,validation_windows=142,
    episodes_lower_FM=sum(p['theia']<p['control'] for p in paired),episodes_higher_FM=sum(p['theia']>p['control'] for p in paired),
    all_episode_pairs=paired,progress=progress,source_sha256=hashes,checkpoint_sha256={a:p['checkpoint_sha256'] for a,p in proofs.items()},
    new_GPU_compute=0,new_training_updates=0,new_rollouts=0,clean_control_success=None,OOD_success=None,
    no_control_benefit_claim=True,interpretation='ActionFMandTheiareadoutonly; fixed80closedloopnotyetcompleted. CompareonlymatchedParchitecture, notraw-memoryhead or differentteachers.')
path=BASE/'matched20000_review.json';assert not path.exists();write(path,result)
lines=['# 动作可见对齐通道：两组20k已完成并独立核验','',
    f"同142窗口/71验证episodes：无对齐动作FM {result['control_action_FM']:.9f}；Theia {result['Theia_action_FM']:.9f}（{100*result['relative_action_FM_change']:+.3f}%）。",
    f"Theia较低{result['episodes_lower_FM']}个episodes、较高{result['episodes_higher_FM']}个；辅助cosine loss {result['Theia_alignment_cosine_loss']:.9f}。",'',
    '| 设置 | 自身15k→20k动作FM变化 | 最后1k动作FM变化 |','|---|---:|---:|']
for arm,p in progress.items():lines.append(f"|{arm}|{100*p['own15000_to20000_relative']:+.3f}%|{100*p['last1000_relative']:+.3f}%|")
lines+=['','两组保持相同P/完整随机head、原C0、clean训练/验证划分和预算；训练只用308训练episodes，累计17788不同窗口。P部署保留，教师仅监督。全部529张量/optimizer/RNG/下一更新与原生采样通过独立核验。','',
    '当前只有拟合/表示读出证据，没有本轮闭环成功率；固定两组各40旧开发案例继续。训练/验证曲线由既有执行器另行生成；本脚本不运行模型、训练或rollout，不选取有利验证点。原模型和结果不改写。','',
    '[逐episode数据和来源哈希](matched20000_review.json)']
(BASE/'matched20000_findings.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['all_episode_pairs','source_sha256','progress']},indent=2))
