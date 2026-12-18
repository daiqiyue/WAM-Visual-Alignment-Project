from joint import *
import yaml
def main():
    check()
    r=load0('receipt.json')
    assert r['paper']==hh('object_supervision.pdf')and r['manifest']==hh('SHA256SUMS')and r['archive']==hh('evidence.zip')
    assert r['portable_verification']and r['executions']==288 and r['cases']==72
    for line in (F/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        if (F/name).exists():assert hh(name)==h,name
        else:
            with zipfile.ZipFile(F/'evidence.zip')as z:assert bt(z.read(name))==h,name
    c=load0('compute.json')
    ix={z['view']:z for z in data('counts.csv')if z['task']=='all'}
    e={x['contrast']:x for x in data('effects.csv')if x['view']=='edited'and x['task']=='all'}
    timing={x['contrast']:x for x in data('timing.csv')if x['view']=='edited'}
    w={x['stage']:x for x in data('transmission.csv')if x['view']=='edited'and x['contrast']=='B-N'}
    both=all(float(e[k]['lo'])>0 for k in ['B-L','B-N'])
    get=lambda q:[float(q[k])for k in ('pp','lo','hi')]
    name='object_locations_terminal_guidance_20261215'
    title='同一物体位置修正移到最后一次速度更新（2026-12-15）'
    record=dict(status='completed',directory=str(F),checkpoint=load0('frozen.json')['checkpoint'],protocol=hh('frozen.json'),exposed_development_only=True,trained_updates=0,physical_starts=24,total_inputs=72,executions=r['executions'],reused_native=72,reused_third=288,steps=r['steps'],blocks=r['blocks'],heldout_reserved_used=0,base_token_count=784,gpu_hours_including_pilot=c['gpu_hours'],edited_successes={k:int(ix['edited'][k])for k in 'NALCB'},edited_denominator=48,contrast_B_L_pp95=get(e['B-L']),contrast_B_N_pp95=get(e['B-N']),change_B_pp95=get(timing['change_B']),interaction_pp95=get(timing['change_B-L']),joint_criterion_passed=both,manuscript=r['paper'],archive=r['archive'],pilot_post_fingerprint='unavailable',pilot_offline_check='passed',terminal_velocity_guidance='completed')
    record['first_site_to_request_fraction']=float(next(x for x in data('gate_summary.csv')if x['view']=='edited'and x['contrast']=='B-L')['retention'])
    p=old.W/'RUN_PLAN.yaml';s=old.W/'STATUS.md';m=old.W/'METHOD_MAPPING.md'
    entry={name:record}
    note=f"""
## {title}

冻结 v184 10k，24 个物理起点，clean、灯光、纹理共 72 个输入，288 条新执行都完成并在模拟器逐条回放。原策略和第三步结果复用。扰动中，首次干预后 B 相对原策略的平均手腕位移从 {float(w['third_wrist']['realized_mm']):.3f} 增至 {float(w['fourth_wrist']['realized_mm']):.3f} 毫米。末步 B {ix['edited']['B']}/48，投影 L {ix['edited']['L']}/48，原策略 {ix['edited']['N']}/48。预设联合标准{'通过'if both else '未通过'}。属于已看过的开发子集。导引修正针对抓取。没有新训练或保留集评测。pilot 的 4 条记录在保存后因数组比较异常退出，独立复核通过且未重跑，缺执行后模型指纹。另两份回执因文件配额失败，原动作文件完整，回执恢复后全部通过 CPU 回放。含该分配共 {c['gpu_hours']:.3f} H100 小时。

[中文分析]({F}/findings.md) · [论文草稿]({F}/object_supervision.pdf) · [逐例]({F}/cases.html) · [回执]({F}/receipt.json)
"""
    how=f"""
## {title}

沿用原动作专家与八路 784-token 视觉输入，第三次速度更新时计算八步 XY 修正，不改变第三次输出，在第四次速度更新时施加。比较手腕 A、物体 B、投影 L、等长 C、原策略 N。两次实验首个共同激活块逐项核对。后续状态允许分歧。真实物体初始 XY 加训练集平均偏移用作事后位置参照。目标与手腕误差、末端移动方向及成功率分开统计，按物理起点在任务内配对重采样。

[协议]({F}/protocol.md) · [采样器]({F}/guide_sampler.py) · [时间交互]({F}/timing.csv) · [物体映射]({F}/roles.json) · [几何分析]({F}/distances.csv)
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