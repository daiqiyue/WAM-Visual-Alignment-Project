from joint import *
import yaml
def main():
    check()
    r=load0('receipt.json')
    assert r['paper']==hh('object_supervision.pdf')and r['manifest']==hh('SHA256SUMS')and r['archive']==hh('evidence.zip')
    assert r['portable_verification']and r['executions']==288 and r['cases']==72
    for line in (F/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1);assert hh(name)==h,name
    c=load0('compute.json')
    ref=confirm('v184_verified.json')
    ix={a['view']:a for a in data('counts.csv')if a['task']=='all'}
    assert [int(ix['edited'][k])for k in 'NALCB']==[26,27,28,27,26]
    e={x['contrast']:x for x in data('effects.csv')if x['view']=='edited'and x['task']=='all'}
    name='object_locations_contact_flow_20261215'
    title='物体位置监督在原生动作流中的传递与闭环核验（2026-12-15）'
    record=dict(status='completed',directory=str(F),checkpoint=load0('frozen.json')['checkpoint'],protocol=hh('frozen.json'),exposed_development_only=True,trained_updates=0,physical_starts=24,total_inputs=72,executions=r['executions'],reused_native=72,steps=r['steps'],blocks=r['blocks'],validation_episodes=42,heldout_reserved_used=0,base_token_count=784,gpu_hours_including_failed=c['gpu_hours'],edited_successes={k:int(ix['edited'][k])for k in 'NALCB'},edited_denominator=48,contrast_B_L_pp95=[float(e['B-L'][k])for k in ['pp','lo','hi']],contrast_B_N_pp95=[float(e['B-N'][k])for k in ['pp','lo','hi']],manuscript=r['paper'],archive=r['archive'],prior_paired_training_rechecked=ref['ordered_updates'],final_insertion_full_policy='not run')
    p=old.W/'RUN_PLAN.yaml';s=old.W/'STATUS.md';m=old.W/'METHOD_MAPPING.md'
    entry={name:record}
    note=f"""
## {title}

冻结 v184 10k，在同一清单的 24 个物理起点、72 个画面输入上，新跑 288 条完整任务并用 CPU 重放核验，另复用 72 条原策略。只用已暴露开发集。48 条灯光或纹理扰动中，原策略 N 26、手腕 A 27、沿线 L 28、等长 C 27、物体 B 26。B 对 L 零胜两负，对 N 各胜一例。没有观察到额外净收益。固定 42 条验证示范，第三步插入 5 mm 修正，最终指令变化平均等效 0.066 mm。最后一步插入保留 5.001 mm，尚未运行该对照的完整任务。其他物理测量单独报告。共 {c['gpu_hours']:.3f} H100 小时，含失败。保留集未使用，未修改旧权重或共享目录。

另核实解除暂停所指的 784-token 续训，5,000 个更新窗口两组逐条同序。旧 15k 对照和 V-JEPA 2 对齐 clean 均 20/20，旧 OOD 开发集分别 66/120、65/120。这是历史实验，未再次训练。

[中文结论]({F}/findings.md) · [论文]({F}/object_supervision.pdf) · [逐例页面]({F}/cases.html) · [复算]({F}/verification.md) · [回执]({F}/receipt.json)
"""
    how=f"""
## {title}

双视角初始图像的 DINOv2 特征与同一线性读出，标签为手腕或物体加训练平均偏移。两种方向对照共享预测。原动作头读取八路 784 个 token 的视频表示。在第三次速度评估，用八步末端响应求最小范数平面命令修正，第四次评估仍由原策略执行。保留原噪声种子与夹爪机制。对同状态、同视觉条件进行四个方向的固定幅度测试，并核对原命令、真实引导、直接相加和仅保留平面变化的八步物理分支。局部对照不计为完整成功率。实际任务只引导抓取，与覆盖放置的阶段控制器有系统差别。原生视频与动作权重均冻结。

[方案]({F}/protocol.md) · [引导]({F}/grasp_field.py) · [采样]({F}/guide_sampler.py) · [机理边界]({F}/mechanism.md) · [配对量]({F}/effects.csv)
"""
    x=yaml.safe_load(p.read_text());addition='\n'+yaml.safe_dump(entry,allow_unicode=True,sort_keys=False)
    if name in x:assert x[name]==record
    else:assert yaml.safe_load(p.read_text()+addition)=={**x,**entry}
    for file,marker,payload in [(p,name,addition),(s,title,note),(m,title,how)]:
        if marker not in file.read_text():
            with file.open('ab')as f:f.write(payload.encode())
    assert yaml.safe_load(p.read_text())[name]==record and note in s.read_text() and how in m.read_text()
    print('PASS registration',name)
if __name__=='__main__':main()