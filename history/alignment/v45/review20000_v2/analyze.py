"""Actual fixed20k endpoint and both completed same-budget controls, CPU only."""
from pathlib import Path
import collections
import json
import os
import statistics
import subprocess
from v33.common import ROOT,now,sha,digest,write

BASE=Path(__file__).resolve().parent
RUN=ROOT/'alignment/v45'


def main():
    plan=json.loads((BASE/'plan.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    proof=json.loads((RUN/'main_endpoint_20000_verified.json').read_text())
    assert proof['status']=='completed' and proof['target']==20000 and proof['start']==15000
    assert proof['all340_parameters_optimizer_RNG_nextupdate_verified'] and proof['native_sampler_label_and_mask_free']
    assert str(proof['training_job'])=='7092966' and str(proof['CPU_job'])=='7092967'
    final=json.loads((ROOT/'alignment/v35/validation_20000_snapshot.json').read_text())
    references=json.loads((ROOT/'alignment/v44/reference_pairs.json').read_text())
    assert references['identity_sha256']==digest({k:v for k,v in references.items() if k!='identity_sha256'})
    paths={'motion':RUN/'outputs/motion_full20000_attempt0/warm_theia/seed0/validation_20000.json'}
    assert (paths['motion'].parent/'step_20000_locked.pt').resolve()==Path(proof['checkpoint']).resolve()
    old_proofs={}
    for arm in ['baseline','patch']:
        old=json.loads((ROOT/f'alignment/v34/verification/{arm}_completed.json').read_text());old_proofs[arm]=old
        assert old['status']=='completed' and old['actual_logged_updates']==20000 and old['actual_episodes']==308
        assert old['exact_sampler_match'] and old['train_validation_overlap']==[]
        assert old['checkpoint']['selected_equals_restore_tested_latest'] and old['checkpoint']['independent_common_C0']
        assert len(old['segments'])==4 and all(r['status']=='completed' for r in old['segments'])
        found=[Path(q) for q in final['source_sha256'] if f'/{arm}_full_to20000_' in q and q.endswith('/validation_20000.json')]
        assert len(found)==1;paths[arm]=found[0]
        assert sha(found[0])==final['source_sha256'][str(found[0])]
        assert {r['checkpoint_sha256'] for r in references['references'][arm].values()}=={old['checkpoint']['sha256']}
    values={arm:json.loads(path.read_text()) for arm,path in paths.items()}
    measured=next(r for r in proof['points'] if r['step']==20000)
    for key in ['mean_action_loss','mean_alignment_loss','mean_uniform_alignment_loss']:assert values['motion'][key]==measured[key]
    keys=[r['sample'] for r in values['motion']['samples']]
    assert len(keys)==142
    assert all(v['windows']==142 and v['episodes']==71 and [r['sample'] for r in v['samples']]==keys for v in values.values())
    comparisons={}
    for reference in ['baseline','patch']:
        episodes=collections.defaultdict(lambda:dict(reference=[],motion=[]));tasks=collections.defaultdict(lambda:dict(reference=[],motion=[]))
        for a,b in zip(values[reference]['samples'],values['motion']['samples']):
            assert a['task_index']==b['task_index'];ep=a['sample'].split(':')[0]
            for grouped,key in [(episodes,ep),(tasks,a['task_index'])]:grouped[key]['reference'].append(a['action_loss']);grouped[key]['motion'].append(b['action_loss'])
        rows=[dict(episode=ep,reference=statistics.mean(d['reference']),motion=statistics.mean(d['motion'])) for ep,d in sorted(episodes.items())]
        assert len(rows)==71
        comparisons[reference]=dict(relative_action_FM_percent=100*(values['motion']['mean_action_loss']/values[reference]['mean_action_loss']-1),
            episodes_lower=sum(r['motion']<r['reference'] for r in rows),episodes_higher=sum(r['motion']>r['reference'] for r in rows),all_episode_pairs=rows,
            all_task_pairs=[dict(task=t,reference=statistics.mean(d['reference']),motion=statistics.mean(d['motion'])) for t,d in sorted(tasks.items())])
    jobs=['7092960','7092962','7092964','7092966','7092967']
    raw=subprocess.check_output(['sacct','-j',','.join(jobs),'-n','-P','--format=JobIDRaw,State,ExitCode,ElapsedRaw'],text=True,timeout=45)
    states={p[0]:dict(state=p[1],exit_code=p[2],seconds=int(p[3])) for line in raw.splitlines() if (p:=line.split('|'))[0] in jobs}
    assert set(states)==set(jobs) and all(v['state']=='COMPLETED' and v['exit_code']=='0:0' for v in states.values())
    train_hours=sum(states[j]['seconds'] for j in jobs[:-1])/3600
    result=dict(status='completed_CPU_fixed20k_matched_validation',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],train_episodes=308,train_windows=17788,validation_episodes=71,validation_windows=142,
        action_FM={a:v['mean_action_loss'] for a,v in values.items()},
        weighted_teacher_loss=values['motion']['mean_alignment_loss'],uniform_teacher_loss=values['motion']['mean_uniform_alignment_loss'],
        reference_uniform_teacher_loss=values['patch']['mean_alignment_loss'],
        uniform_teacher_relative_percent=100*(values['motion']['mean_uniform_alignment_loss']/values['patch']['mean_alignment_loss']-1),
        comparisons=comparisons,all_actual_final_segment_points=proof['points'],scheduler=states,
        motion_main_four_segments_allocated_GPU_hours=train_hours,
        cost_scope='Main20k only; excludes independent qualification and historical shared teacher-cache generation, not total methodcost. Evaluation GPUhours unavailable until completed.',
        checkpoint_sha256=proof['checkpoint_sha256'],source_proof_sha256=sha(RUN/'main_endpoint_20000_verified.json'),
        sources_sha256={str(path):sha(path) for path in paths.values()},
        evaluation='Fixed140 development rollout pipeline progressing; no complete success summary yet',OOD_success=None,
        new_training=0,new_GPU_compute=0,new_rollouts_in_this_CPU_analysis=0,
        interpretation='Same20k/C0/data/window schedule/mainactionarchitecture. Weightedloss not ranked againstuniform. Teacherreadout oractionFM isnot closedloopbenefit. Allrawoutcomes to bekept, not successfiltered.')
    write(BASE/'result.json',result)
    lines=['# Clean运动加权：固定20k完成后的完整匹配验证','','308训练episodes/17788不同窗口，独立71验证episodes/142窗。所有340参数、optimizer/RNG/下一更新、原生采样和无教师/权重输入执行通过。发布C0见过libero_all，后训练仅cleanLIBERO10。','','| 设置 | 动作FM | 均匀Theia目标loss |','|---|---:|---:|']
    for arm in ['baseline','patch','motion']:
        teacher=None if arm=='baseline' else values[arm].get('mean_uniform_alignment_loss',values[arm]['mean_alignment_loss'])
        lines.append(f"|{arm}|{values[arm]['mean_action_loss']:.9f}|"+('unavailable' if teacher is None else f'{teacher:.9f}')+'|')
    for arm in ['patch','baseline']:
        c=comparisons[arm];lines+=['',f"相对{arm}，motion动作FM变化{c['relative_action_FM_percent']:+.4f}%；71episodes较低{c['episodes_lower']}、较高{c['episodes_higher']}。"]
    lines+=['',f"共同均匀教师读出loss相对普通Theia变化{result['uniform_teacher_relative_percent']:+.4f}%。运动加权目标与均匀目标不同，不比较二者MSE大小就排名。",'',
        f"四个5k主训练段实际共{train_hours:.3f}分配GPU小时；不含资格检查及既有共享教师缓存生成，因此不是方法总成本。",'',
        '固定140开发rollout已由原控制器推进，复用280旧匹配控制；完整成功率尚未得到，保持unavailable。这里不是控制收益报告，不能把辅助loss改善或动作变化当作OOD提升。不按中间val或成功率挑有利checkpoint，保留原20k锁定终点。', '',
        '[全部71episode/10task配对、真实点和来源](result.json) · [20k独立核验](../main_endpoint_20000_verified.json) · [评测控制器实际状态](../main_controller_status.json)','']
    (BASE/'findings.md').write_text('\n'.join(lines))
    write(BASE/'completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],result_sha256=sha(BASE/'result.json')))
    print(json.dumps({k:v for k,v in result.items() if k not in ['comparisons','all_actual_final_segment_points','scheduler','sources_sha256']},indent=2))


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'failure.json',dict(status='failed_CPU_review_no_training_or_rollout_impact',utc=now(),error=traceback.format_exc()))
        raise
