"""Verify actual executed trials and score the clean-defined first target acquisition."""
import csv
import os
import sys
from pathlib import Path
import numpy as np
from research_week_20261204.causal_approach.gate import read,sha,save_csv
from research_week_20261204.causal_approach.replay import first_grasp
from research_week_20261204.motion_direct_physics.measure import trajectory
from v243_target_approach import replay
from v149_background_contact_replay.replay import Trace,touching
from simulator_logging import prepare_simulator_logging

HERE=Path(__file__).resolve().parent
W=HERE.parent
ALIGN=W.parent

def run(task,root):
    out=root/f'task_{task:02d}';out.mkdir()
    sys.path.insert(0,str(replay.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(ALIGN.parent/'phase1/configs/libero')
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv
    cfg={c['case_id']:c for c in read(W/'motion_direct/lock.json')['cases']}
    native={r['case_id']:r for r in read(ALIGN/'v184_query_free_wrist_policy/development/summary.json')['rows']
            if r['arm']=='query_free_wrist_alignment'}
    mapping=read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
    plan=read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks']
    source=HERE/'development/rollouts.csv'
    assert sha(source)==read(HERE/'development/completed.json')['tables']['rollouts.csv']
    with source.open() as f: rows=[r for r in csv.DictReader(f) if int(r['task'])==task]
    assert len(rows)==12
    result=[];assets=replay.VENDOR/'libero/libero'
    for r in rows:
        cid=r['case'];folder=Path(r['metadata']).parent;meta=read(folder/'verified.json')
        original_folder=Path(native[cid]['metadata']).parent
        assert sha(original_folder/'metadata.json')==native[cid]['metadata_sha256']==meta['reference']
        start=read(original_folder/'first_input.json')
        current_metadata=read(folder/'metadata.json')
        if 'instruction' in current_metadata:
            assert current_metadata['instruction']==start['instruction']
        else:
            assert current_metadata['base_task_name']==cfg[cid]['spec']['base_task_name']
        t=mapping[start['instruction']]
        target,={s['target'] for s in plan[str(t)]['samples'] if s['split']=='train'}
        spec=cfg[cid]['spec']
        env=ControlEnv(str(assets/'bddl_files/libero_10'/(spec['base_task_name']+'.bddl')),
                       has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        original=env.step
        tracer=None;counter=-10;codes=[];positions=[]
        def step(cmd):
            nonlocal tracer,counter
            answer=original(cmd);counter+=1
            if counter<0:return answer
            if tracer is None:tracer=Trace(env)
            data=env.sim.data;ix=tracer.names.index(target)
            pairs=[(data.contact[j].geom1,data.contact[j].geom2) for j in range(data.ncon)]
            codes.append(touching(pairs,*tracer.finger_geoms,[tracer.targets[ix]])[0])
            positions.append(data.body_xpos[tracer.bodies[ix]].copy())
            return answer
        env.step=step
        try:
            proof=dict(metadata_sha256=meta['metadata'],actions_sha256=meta['actions'],proprio=start['proprio_sha256'])
            trajectory(env,folder,proof,spec,target,np.zeros(3),1,r['arm'],cid,task,r['category'],assets)
        finally:env.close()
        assert len(positions)==meta['steps']+1
        event=first_grasp(codes,positions)
        result.append(dict(case=cid,arm=r['arm'],category=r['category'],task=task,success=int(r['success']),
                object=target,stable_target=int(event is not None),first_registered_step=event,steps=meta['steps']))
    save_csv(out/'trials.csv',result)
    print('verified',task,len(result))

def report(root):
    source=W/'causal_approach/replay_7551499'
    assert sha(source/'cases.csv')==read(source/'completed.json')['scores_sha256']
    with (source/'cases.csv').open() as f:
        old={r['case']:r for r in csv.DictReader(f) if r['method']=='observed'}
    rows=[]
    for t in range(10):
        with (root/f'task_{t:02d}/trials.csv').open() as f:rows.extend(csv.DictReader(f))
    assert len(rows)==120 and len(old)==40
    for r in rows:
        r['native_stable']=int(old[r['case']]['contact']!='')
        r['native_success']=int(old[r['case']]['success'])
    save_csv(root/'trials.csv',rows)
    table=[]
    for cat in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        for arm in ('state_only','dino','dino_shuffled'):
            sub=[r for r in rows if r['arm']==arm and (r['category']!='Clean' if cat=='OOD' else r['category']==cat)]
            success=np.array([int(r['success']) for r in sub],bool)
            target=np.array([int(r['stable_target']) for r in sub],bool)
            base=np.array([r['native_stable'] for r in sub],bool)
            table.append(dict(category=cat,arm=arm,n=len(sub),registered=int(target.sum()),native_registered=int(base.sum()),
                   target_gained=int(np.sum(target&~base)),target_lost=int(np.sum(~target&base)),failed_after_registered=int(np.sum(~success&target)),
                   failed_without_registered=int(np.sum(~success&~target))))
    save_csv(root/'summary.csv',table)
    note=['# 闭环中的目标抓持','',
          '120 条现场执行的完整动作通过 CPU 物理重放，复现了初始物理、本体、命令、终止步数和实际成功结果。原生 40 条此前已核验，复用其注册记录。计分对象由同任务的 clean 训练示范固定。双指同时接触至少三步且物体随后 24 步移动至少 2 cm 记为一次抓持。','',
          '| 环境 | 方法 | 实际抓到目标 | 原生抓到目标 | 抓到后任务仍失败 |','|---|---|---:|---:|---:|']
    for x in table:
        if x['category'] not in ('Clean','OOD'):continue
        note.append('| {category} | {arm} | {registered}/{n} | {native_registered}/{n} | {failed_after_registered} |'.format(**x))
    note+=['','多物体任务可能采用其他目标顺序。这里的抓持与正式任务谓词分开计分。','',
           '[逐条物理检查](trials.csv) · [按扰动分类](summary.csv)']
    (root/'findings.md').write_text('\n'.join(note)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='report':report(Path(sys.argv[2]))
    else:run(int(sys.argv[1]),Path(sys.argv[2]))
