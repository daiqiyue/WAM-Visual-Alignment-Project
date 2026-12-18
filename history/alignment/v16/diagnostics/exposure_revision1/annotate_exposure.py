"""All fixed cases, annotated before new closed-loop outcomes; no policy changes."""
from collections import Counter
import csv
import datetime
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'alignment/v16'
HERE=Path(__file__).resolve().parent
FAMILIES=('motion_blur','gaussian_blur','zoom_blur','fog','glass_blur')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    frozen=read(HERE/'exposure_plan.json')
    for path,expected in frozen['sources'].items():assert sha(ROOT/path)==expected,path
    plan=read(BASE/'training_plan.json');cache=read(BASE/'cache_plan.json');admission=read(BASE/'cache_admission.json')
    assert admission['passed'] and admission['plan_sha256']==cache['identity_sha256']
    assert plan['identity_sha256']==frozen['training_plan_sha256']
    # No checkpoint, rollout, reward or success outcome is read by this program.
    train=Counter();validation=Counter()
    for record in cache['records']:
        augmentation=admission['lookup'][record['id']]['augmentation']
        if augmentation['branch']!='official_external_optical':continue
        cell=f"{augmentation['family']}:severity{augmentation['severity']}"
        if record['role']=='train_update':train[cell]+=1
        elif record['role']=='validation_optical':validation[cell]+=1
    assert len(train)==50
    rows=[];sensors=Counter()
    for case in plan['evaluation_cases']:
        spec=case['spec'];row=dict(case_id=case['case_id'],task_index=case['task_index'],suite=case['suite'],category=case['category'],
            base_task_name=spec['base_task_name'],Plus_id=spec.get('id'),Plus_name=spec.get('name'),policy_seed=spec['policy_seed'],
            optical_family='',optical_severity='',same_family_and_severity_in_admitted_training_cache=None,
            cached_training_visits_for_optical_cell=None,validation_windows_for_optical_cell=None)
        if case['category']=='Sensor Noise':
            match=re.search(r'_noise_(\d+)$',spec['name']);assert match
            number=int(match.group(1));assert 1<=number<=50
            family=FAMILIES[(number-1)//10];severity=(number-1)%10+1;cell=f'{family}:severity{severity}'
            assert train[cell]>0;sensors[family]+=1
            row.update(optical_family=family,optical_severity=severity,same_family_and_severity_in_admitted_training_cache=True,
                cached_training_visits_for_optical_cell=train[cell],validation_windows_for_optical_cell=validation[cell],
                interpretation='Known-family/known-severity optical augmentation; development physical-start disjointness from training is not established here')
        elif case['category']=='Light Conditions':
            row['interpretation']='Image gain/contrast/channel/noise augmentation exists; it is not identical to simulator lighting and shadows'
        elif case['category']=='Background Textures':
            row['interpretation']='No explicit texture replacement in this v16 recipe; photometric/optical augmentation still changes background pixels'
        else:row['interpretation']='Clean task; released C0 saw libero_all, post-training LIBERO-10 only'
        rows.append(row)
    assert len(rows)==40 and sum(sensors.values())==10
    target=HERE/'fixed_case_training_exposure.json';assert not target.exists()
    result=dict(status='completed_CPU_annotation_before_new_policy_outcomes',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=plan['identity_sha256'],cases_sha256=plan['evaluation_cases_sha256'],sources=frozen['sources'],cases=rows,
        sensor_cases_by_family=dict(sensors),admitted_cache_training_cell_visits=dict(train),fixed_validation_cell_counts=dict(validation),
        counts_scope='5000 planned inputs already cached/admitted; not a claim5000 updates are complete',
        policy_checkpoints_read=0,policy_outcomes_read=0,new_GPU_jobs=0,new_policy_rollouts=0,
        limitation='Known corruptions on exposed development tasks are not an unseen-family test or a full LIBERO-Plus benchmark')
    target.write_text(json.dumps(result,indent=2)+'\n')
    with (HERE/'fixed_case_training_exposure.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# v16 固定开发案例与训练扰动的对应关系','',
        '在新闭环结果产生前，仅从固定案例、官方源码和已审核缓存标注；没有读取模型成败、checkpoint或reward。全部40案例保留。',
        '', '| 传感器算子 | 案例数 |', '|---|---:|']
    for family in FAMILIES:lines.append(f'| {family} | {sensors[family]} |')
    lines+=['','10个传感器案例对应的family×severity均在本轮5000输入缓存中；因此完成计划训练后的成绩属于已知家族/已知强度、不同场景轨迹的开发检验。不是10种独立传感器家族。',
        '','5000更新当前仍需实际训练和CPU终审，本文件只证明缓存覆盖，不把排队或缓存当作训练完成。',
        '','光度图像变换不等于真实渲染光源/阴影变化；v16没有显式替换背景纹理。不能因为训练增强存在，就说每类OOD与训练完全相同。C0的libero_all先验保留。',
        '','后续报告应同时保留Light/Background/Sensor总表和这份逐案例标注；单一算子仅1–5例，按算子拆分只是诊断，不能宣称普遍统计显著性。']
    (HERE/'fixed_case_training_exposure.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['sources','cases','admitted_cache_training_cell_visits','fixed_validation_cell_counts']},indent=2))

if __name__=='__main__':main()
