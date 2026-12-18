"""Fix broader clean data coverage before selecting a subsequent method.

Metadata only: no training admission, model forward, image transforms or Plus
observations. New to this continuation schedule, not necessarily unseen by C0.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=Path(__file__).resolve().parent
SOURCE=ROOT/'alignment/policy_reference_alignment/training_plans/reference_control.json'
SEED='clean_dense_original_frames_20261124_v1'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def main():
    assert not (BASE/'plan.json').exists()
    manifest=json.loads((ROOT/'dataset_split_v3.json').read_text())
    old=json.loads(SOURCE.read_text())
    episodes=[e for e in manifest['episodes'] if e['split']=='train' and e['length']>=9]
    validation={e['episode_index'] for e in manifest['episodes'] if e['split']=='validation'}
    excluded={(r['window']['episode_index'],r['window']['frame']) for r in old['schedule']}
    assert len(episodes)==308 and len(excluded)==4880
    pools={}
    for ep in episodes:
        eid,n=ep['episode_index'],ep['length']
        for stage in range(3):
            candidates=[f for f in range(n*stage//3,n*(stage+1)//3) if (eid,f) not in excluded]
            pools[eid,stage]=sorted(candidates,key=lambda f:digest([SEED,'frame',eid,f]),reverse=True)
        assert any(pools[eid,stage] for stage in range(3)), ('No fresh position remains',eid)
    groups={t:sorted([e for e in episodes if e['task_index']==t],
                    key=lambda e:digest([SEED,'episode',e['episode_index']])) for t in range(10)}
    assert all(sum(len(pools[e['episode_index'],s]) for e in groups[t] for s in range(3))>=2000 for t in range(10))
    visits=Counter();schedule=[]
    for ordinal in range(20000):
        task=ordinal%10;group=groups[task];selected=None
        for attempt in range(len(group)):
            visit=visits[task];visits[task]+=1
            rank=visit%len(group);ep=group[rank]
            preferred=(rank+visit//len(group))%3
            for shift in range(3):
                stage=(preferred+shift)%3;pool=pools[ep['episode_index'],stage]
                if pool:
                    frame=pool.pop();selected=(ep,frame,stage);break
            if selected:break
        assert selected is not None, ('No available position',ordinal,task)
        ep,frame,stage=selected
        spec=dict(episode_index=ep['episode_index'],frame=frame,task_index=task,split='train')
        schedule.append(dict(index=10000+ordinal,window=spec,
            reference=dict(key=f"episode{ep['episode_index']}:frame{frame}"),
            stage=stage,future_video_all_valid=frame+8<ep['length']))
    keys={(r['window']['episode_index'],r['window']['frame']) for r in schedule}
    used={e for e,_ in keys};assert len(keys)==20000 and len(used)==308
    assert not keys&excluded and not used&validation
    coverage=[]
    for task in range(10):
        subset=[r for r in schedule if r['window']['task_index']==task]
        coverage.append(dict(task=task,updates=len(subset),distinct_windows=len(subset),
          episodes=len({r['window']['episode_index'] for r in subset}),
          thirds=dict(Counter(r['stage'] for r in subset)),
          full_future_video_windows=sum(r['future_video_all_valid'] for r in subset)))
    files=[Path(__file__),SOURCE,ROOT/'dataset_split_v3.json',ROOT/'alignment/v3/data.py',ROOT/'alignment/v6/data.py']
    plan=dict(status='completed_metadata_schedule_not_policy_training_admission',seed=SEED,
      common_initialization=old['initialization'],new_updates=20000,schedule=schedule,
      episode_count=308,unique_windows=20000,available_train_positions=sum(e['length'] for e in episodes),
      validation_episodes_used=0,overlap_with_previous4880_windows=0,
      task_coverage=coverage,actual_video_FM_eligible=sum(r['future_video_all_valid'] for r in schedule),
      same_schedule_for_all_future_comparison_arms=True,original_loader_tail_masks_retained=True,
      new_policy_updates=0,new_GPU_calls=0,new_rollouts=0,new_Shared_assets=0,
      scope='Original clean training frames only. Fresh relative to the just-completed5k window list; no claim these images are unseen by published LIBERO-all pretraining or the whole C0 lineage. Teachers, method, learning rate and training admission are not selected by this schedule.',
      sources={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    plan['identity_sha256']=digest(plan)
    (BASE/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    lines=['# 更充分的clean帧覆盖：固定数据清单', '',
      '仅CPU元数据准备已完成，没有启动新训练或GPU前向。该清单可供后续所有方法共用；方法和资源仍须单独准入。', '',
      '308个训练episodes中确定性选取20000个不同窗口，每任务2000，覆盖三个阶段，按episode轮转并在不足时使用仍有帧的episode。原尾部动作/video有效mask规则保留。', '',
      f"占82651个可用当前位置的{20000/82651*100:.3f}%；排除刚完成5k清单中的全部4880窗口，不重复计不同噪声为新RGB。独立71个验证episodes没有进入训练。", '',
      '这个“不重复”只相对于上述5k清单，不是模型生命周期内未见图像；发布C0见过libero_all。没有Plus图像、样式参数、视觉增强或新latent增强。', '',
      '| 任务 | 更新/独立窗口 | episodes | 三阶段窗口数 | 完整future video有效窗 |',
      '|---|---:|---:|---|---:|']
    for r in coverage:
        lines.append(f"|{r['task']}|{r['updates']}|{r['episodes']}|{r['thirds']}|{r['full_future_video_windows']}|")
    lines += ['', '下一轮若使用此清单，所有比较组须从共同C0和完整优化器独立开始、使用相同20k样本/噪声规则，并单独固定checkpoint/验证/开发评测。不能将数据覆盖或预算变化的效果全归给新alignment。当前配对5k的终点、案例和结果不改变。', '',f"清单SHA身份：`{plan['identity_sha256']}`。"]
    (BASE/'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(identity=plan['identity_sha256'],coverage=coverage,windows=20000,
                         overlap_previous=0,new_policy_updates=0),ensure_ascii=False))


if __name__=='__main__':main()
