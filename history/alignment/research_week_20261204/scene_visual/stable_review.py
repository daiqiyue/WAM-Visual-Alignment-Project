import csv,json,statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    out,=HERE.glob('stable_*/verified.json')
    result=json.loads(out.read_bytes());r=[]
    for f in out.parent.glob('task_*/reset.jsonl'):
        r.extend(json.loads(x) for x in f.read_text().splitlines())
    grouped={}
    for row in r:grouped.setdefault(row['episode'],{})[row['arm']]=row
    assert len(r)==280 and len(grouped)==70
    diffs=[]
    for e,v in grouped.items():
        assert len(v)==4 and len({tuple(x['start_hashes']) for x in v.values()})==1
        prior,again=v['mean'],v['repeat_mean']
        assert [prior[k] for k in ('commands','source','executed','success')]==[again[k] for k in ('commands','source','executed','success')]
        if (prior['executed'],prior['success'])!=(prior['old_mean_steps'],prior['old_mean_success']):
            diffs.append(dict(episode=e,old_steps=prior['old_mean_steps'],steps=prior['executed'],old_success=prior['old_mean_success'],success=prior['success']))
    other=json.loads((HERE/'heldout_readout.json').read_bytes())
    result.update(repeated_starts_exact=70,same_start_fields_per_trial=7,total_control_steps=sum(x['executed'] for x in r),old_baseline_differences=diffs,location=other)
    (out.parent/'paired_audit.json').write_text(json.dumps(result,indent=2))
    s=result['scores'];p=result['pairs'];m=other['variable']
    doc=['# 首帧图像预测完整任务布局','','308 条 clean 训练示范上拟合每任务的 DINOv2 空间读出。部署根据一对相机首帧估计全部目标的位置，选择一条训练示范，并按预计布局修正整段手部轨迹。70 个验证开局的物理状态独立于训练集。每一组均为同一个开局重新创建模拟器，执行真实控制命令。','','| 控制器输入 | 变化目标平均定位误差 | 2 cm 内的目标数 | 完成整个 clean 任务 |','|---|---:|---:|---:|']
    for a,label in [('mean','任务平均布局'),('shuffled','错配图像与布局监督'),('dino','正确 DINOv2 监督')]:
        doc.append(f"| {label} | {m[a]['mean_cm']:.2f} cm | {m[a]['under_2cm']}/{m[a]['n']} | {s[a]}/70 |")
    doc+=['',f"正确视觉对任务均值新增 {p['mean']['wins']} 个成功、失去 {p['mean']['losses']} 个，对错配监督新增 {p['shuffled']['wins']} 个、失去 {p['shuffled']['losses']} 个。定位指标中的 208 个目标分布在 70 个开局中。",'',f"70 个开局的重复均值对照逐步动作全部相同。与早期模拟器设置相比，{len(diffs)} 个均值对照的终止步数或成败发生变化，详见逐案核查。真实布局的 60/70 是此前独立的可行性诊断。",'','预先登记的直接开发评测门槛'+('已通过。' if result['eligible_for_development'] else '未通过。'),'','[完整动作核查](%s/paired_audit.json) · [逐案例成功记录](%s/cases.csv) · [定位读出](heldout_readout.json) · [配对修正](validation_parity/protocol.md)'%(out.parent.name,out.parent.name)]
    (HERE/'clean_findings.md').write_text('\n'.join(doc)+'\n')
if __name__=='__main__':main()
