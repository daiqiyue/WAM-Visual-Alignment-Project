"""CPU-only matched same-budget142-window review of already verified5k training."""
from pathlib import Path
import collections
import json
import statistics
import subprocess
from v33.common import ROOT,now,sha,write
BASE=ROOT/'alignment/v45'

def main():
    proof=json.loads((BASE/'main_endpoint_5000_verified.json').read_text());assert proof['status']=='completed' and proof['target']==5000
    assert proof['all340_parameters_optimizer_RNG_nextupdate_verified'] and proof['native_sampler_label_and_mask_free']
    ids={str(proof['training_job']),str(proof['CPU_job'])};raw=subprocess.check_output(['sacct','-j',','.join(sorted(ids)),'-n','-P','--format=JobIDRaw,State,ExitCode'],text=True,timeout=45)
    states={p[0]:p[1:3] for line in raw.splitlines() if (p:=line.split('|'))[0] in ids};assert set(states)==ids and all(v==['COMPLETED','0:0'] for v in states.values())
    reference=json.loads((ROOT/'alignment/v34/all_5000_milestone.json').read_text());assert reference['status']=='completed'
    paths={'motion':BASE/'outputs/motion_full5000_attempt0/warm_theia/seed0/validation_05000.json'}
    for arm in ['baseline','patch']:
        record=reference['arms'][arm];assert record['optimizer_updates']==5000 and record['exact_common_sampler'] and record['selected_equals_restore_tested_latest']
        path=Path(record['checkpoint']).parent/'validation_05000.json';assert record['evidence'][str(path)]==sha(path)
        paths[arm]=path
    data={a:json.loads(p.read_text()) for a,p in paths.items()}
    keys=[r['sample'] for r in data['motion']['samples']]
    assert len(keys)==142 and all([r['sample'] for r in d['samples']]==keys and d['episodes']==71 and d['windows']==142 for d in data.values())
    pairs={}
    for arm in ['baseline','patch']:
        grouped=collections.defaultdict(lambda:dict(reference=[],motion=[]))
        for a,b in zip(data[arm]['samples'],data['motion']['samples']):
            assert a['task_index']==b['task_index'];ep=int(a['sample'].split(':')[0].replace('episode',''));grouped[ep]['reference'].append(a['action_loss']);grouped[ep]['motion'].append(b['action_loss'])
        rows=[dict(episode=ep,reference=statistics.mean(r['reference']),motion=statistics.mean(r['motion'])) for ep,r in sorted(grouped.items())];assert len(rows)==71
        pairs[arm]=dict(episodes_lower=sum(r['motion']<r['reference'] for r in rows),episodes_higher=sum(r['motion']>r['reference'] for r in rows),
            action_FM_relative_percent=100*(data['motion']['mean_action_loss']/data[arm]['mean_action_loss']-1),all_episode_pairs=rows)
    result=dict(status='completed_CPU_existing_verified_logs',utc=now(),update=5000,train_episodes=308,distinct_training_windows=4877,validation_episodes=71,validation_windows=142,
        action_FM={a:d['mean_action_loss'] for a,d in data.items()},motion_uniform_teacher_loss=data['motion']['mean_uniform_alignment_loss'],reference_uniform_teacher_loss=data['patch']['mean_alignment_loss'],
        uniform_teacher_loss_relative_percent=100*(data['motion']['mean_uniform_alignment_loss']/data['patch']['mean_alignment_loss']-1),
        motion_weighted_teacher_loss=data['motion']['mean_alignment_loss'],paired=pairs,all_actual_motion_validation_points=proof['points'],
        sources_sha256={str(p):sha(p) for p in paths.values()},main5000_proof_sha256=sha(BASE/'main_endpoint_5000_verified.json'),
        new_GPU_compute=0,new_training_updates=0,new_rollouts=0,OOD_success=None,
        interpretation='Primarymotionvsuniformpatchsamearchitecture/teacher/5kbudget;baselinecontextalsoincluded. Weightedlossnotcross-ranked. FineactionFMdifferencesdonotproveOODbenefit. Original20k/fixed140planunchanged.')
    p=BASE/'matched5000_review.json';assert not p.exists();write(p,result)
    lines=['# Clean运动区域加权：首5k已完成','',
        '| 设置 | 同142窗动作FM | 均匀Theia目标loss |','|---|---:|---:|',
        f"|无对齐基线|{data['baseline']['mean_action_loss']:.9f}|unavailable|",
        f"|均匀Theia对照|{data['patch']['mean_action_loss']:.9f}|{data['patch']['mean_alignment_loss']:.9f}|",
        f"|运动加权Theia|{data['motion']['mean_action_loss']:.9f}|{data['motion']['mean_uniform_alignment_loss']:.9f}|",'',
        f"相对直接匹配的均匀Theia，动作FM变化{pairs['patch']['action_FM_relative_percent']:+.4f}%，较低{pairs['patch']['episodes_lower']}个验证episodes、较高{pairs['patch']['episodes_higher']}个。共同的均匀教师读出loss变化{result['uniform_teacher_loss_relative_percent']:+.3f}%；不与优化所用的加权loss直接排名。",'',
        '308个训练episodes/4877不同窗口；71个独立验证episodes/142窗。全部340张量、optimizer/RNG/下一更新与无标签/权重推理通过，源job7092960/7092961已COMPLETED0:0。', '',
        '动作拟合差别极小，尚无本轮OOD成绩；不能据此认定鲁棒性提高。原固定20k/140开发协议继续，不选取更有利的中间checkpoint。以下来源包括旧失败恢复后的真实5k对照路径，未把旧中断attempt误算完成。', '',
        '[全部71episode配对/原始验证点/来源哈希](matched5000_review.json)']
    (BASE/'matched5000_findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['paired','all_actual_motion_validation_points','sources_sha256']},indent=2))
if __name__=='__main__':main()
