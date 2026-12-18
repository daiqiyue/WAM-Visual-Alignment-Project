"""Actual fixed-prefix training exposure, with task IDs mapped by instructions."""
import argparse
from collections import Counter
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
from v16.prepare_training import ROOT,BASE,MODES,read,sha

HERE=Path(__file__).resolve().parent

def save_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    parser=argparse.ArgumentParser();parser.add_argument('--through',type=int,required=True);args=parser.parse_args()
    frozen=read(HERE/'plan.json');plan=read(BASE/'training_plan.json')
    assert plan['identity_sha256']==frozen['training_plan_sha256'] and args.through in frozen['allowed_steps']
    for name,expected in frozen['sources'].items():assert sha(ROOT/name)==expected,name
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    native=read(ROOT/'alignment/v14/paired_data/plan.json');windows={w['key']:w for w in native['windows']}
    admission=read(BASE/'cache_admission.json');manifest=read(ROOT/'dataset_split_v3.json')
    episodes={e['episode_index']:e for e in manifest['episodes']}
    official={}
    for case in plan['evaluation_cases']:
        if case['suite']=='clean':
            name=case['spec']['base_task_name'];instruction=re.split(r'_SCENE\d+_',name,maxsplit=1)[1].replace('_',' ')
            assert instruction not in official
            official[instruction]=dict(official_eval_task_index=case['task_index'],base_task_name=name)
    assert len(official)==10
    destination=HERE/f'actual_{args.through:05d}';assert not destination.exists();destination.mkdir()
    all_rows=[];reports=[];tasks=[];common_augmentations=None
    for mode in MODES:
        out=BASE/'outputs'/plan['labels']['full']/mode/'seed0';lines=(out/'updates.jsonl').read_text().splitlines(True)
        assert len(lines)>=args.through;rows=[json.loads(line) for line in lines[:args.through]]
        assert [r['sample'] for r in rows]==plan['training_sequence'][:args.through]
        stage=Counter();optical=Counter();branches=Counter();train_episodes=set();real_windows=set();augmentations=[]
        for index,row in enumerate(rows):
            w=windows[row['sample']];ep=episodes[w['episode_index']]
            assert ep['split']==w['split']=='train' and row['episode_index']==w['episode_index']
            assert row['task_index']==w['task_index']==ep['task_index'] and w['instruction'] in official
            fraction=w['frame']/max(w['episode_length']-1,1);assert 0<=fraction<=1
            quarter=min(int(fraction*4),3);stage[quarter]+=1
            aug=row['augmentation'];assert aug==admission['lookup'][f'train:{index:05d}']['augmentation']
            augmentations.append(aug);branches[aug['branch']]+=1
            family=aug.get('family');severity=aug.get('severity')
            if family:optical[f'{family}:severity{severity}']+=1
            train_episodes.add(w['episode_index']);real_windows.add(w['key'])
            all_rows.append(dict(model=mode,update=index+1,sample=w['key'],dataset_task_index=w['task_index'],
                **official[w['instruction']],episode_index=w['episode_index'],frame=w['frame'],episode_length=w['episode_length'],
                normalized_episode_position=fraction,episode_quarter=quarter,instruction=w['instruction'],
                augmentation_branch=aug['branch'],optical_family=family,optical_severity=severity,
                original_clean_video_FM_applied=row['video_loss'] is not None))
        if common_augmentations is None:common_augmentations=augmentations
        else:assert common_augmentations==augmentations
        validation={int(s.split(':')[0][7:]) for s in native['sequence']['validation']}
        all_validation={e['episode_index'] for e in manifest['episodes'] if e['split']=='validation'}
        assert not train_episodes&all_validation and len(train_episodes)==308 and len(all_validation)==71
        subset=[r for r in all_rows if r['model']==mode]
        for task in range(10):
            selected=[r for r in subset if r['official_eval_task_index']==task];assert selected
            tasks.append(dict(model=mode,official_eval_task_index=task,base_task_name=selected[0]['base_task_name'],
                dataset_task_index=selected[0]['dataset_task_index'],optimizer_updates=len(selected),
                unique_episodes=len({r['episode_index'] for r in selected}),unique_windows=len({r['sample'] for r in selected}),
                quarters={str(q):sum(r['episode_quarter']==q for r in selected) for q in range(4)}))
        reports.append(dict(model=mode,optimizer_updates=args.through,unique_real_windows=len(real_windows),unique_train_episodes=len(train_episodes),
            original_validation_episodes_excluded=len(all_validation),fixed_offline_validation_episodes=len(validation),
            episode_quarter_counts={str(q):stage[q] for q in range(4)},augmentation_branches=dict(branches),
            actual_optical_joint_cells=len(optical),actual_optical_joint_cell_counts=dict(optical),
            original_clean_video_FM_updates=sum(r['original_clean_video_FM_applied'] for r in subset),
            updates_prefix_sha256=hashlib.sha256(''.join(lines[:args.through]).encode()).hexdigest()))
    save_csv(destination/'all_actual_visits.csv',all_rows);save_csv(destination/'per_task.csv',tasks)
    result=dict(status='completed_actual_prefix_CPU_coverage',CPU_job=os.environ['SLURM_JOB_ID'],recorded_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=plan['identity_sha256'],through=args.through,models=reports,per_task=tasks,
        paired_augmentation_metadata_exact=True,phase_bins='quarters of demonstration length in converted indices, not semantic task-stage labels',
        task_mapping='Dataset and official evaluation task numbering differ; joined by exact canonical instruction, never equal integer alone',
        new_GPU_jobs=0,new_policy_rollouts=0,success_rate=None,
        interpretation='Repeated exposures and different noise draws are not new independent physical demonstrations')
    (destination/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=[f'# v16 实际{args.through}次更新的数据覆盖','',result['task_mapping'],'',result['phase_bins'],'',
        '所有统计来自实际已写出的更新行，而非未消费的缓存或作业计划。覆盖各episode位置不等于已标注抓取/放置等语义阶段。两组序列和增强metadata逐条一致。',
        '','每次更新包括clean与增强actionFM；原有clean videoFM仅在窗口真实future全有效时应用。该条件未因方法改变。',
        '','训练/验证原308/71 episode划分仍独立；只使用10个固定验证episode做离线曲线。旧开发闭环物理起点是否与训练重合仍未核实。',
        '','重复同一窗口和不同噪声不计新示范。实际访问表见all_actual_visits.csv，任务编号对应见per_task.csv。',
        '',json.dumps(reports,ensure_ascii=False,indent=2)]
    (destination/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['models','per_task']},indent=2))

if __name__=='__main__':main()
