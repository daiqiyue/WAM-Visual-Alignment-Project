from mbase import *
import yaml,reproduce
def main():
    check();root=old.W
    p=info('receipt.json')
    assert p['archive']==code('results.zip')and p['manifest']==code('SHA256SUMS')and p['study']==code('object_locations.pdf')
    assert p['executions']==22128 and p['steps']==5984787 and p['starts']==1188
    for item in ('SHA256SUMS','motion_SHA256SUMS'):
        for s in (F/item).read_text().splitlines():
            x,n=s.split('  ',1);assert code(n)==x,n
    for k,v in reproduce.verify(F/'results.zip').items():assert v==p[k]
    c=info('compute.json')
    h={(r['fit'],r['group'],r['contrast']):[float(r[w])for w in ['pp','lo','hi']]for r in data('combo_contrasts.csv')}
    assert all(h['halves',g,'B-L'][1]>0 for g in ['joint','extra'])
    assert h['halves','extra','B-A'][1]<0
    name='object_locations_phase_policy_20261215'
    title='2026-12-15　物体位置监督与手腕预测的方向差异，分阶段动作控制器'
    entry={name:dict(status='completed',path=str(F),study='frozen visual readouts and a phase-aligned feedback motion per task',tasks=[int(t)for t in T],clean_train=186,validation=42,disjoint_train_fits=[95,91],fixed_joint_starts=384,scored_closed_loops=p['executions'],unique_starts=p['starts'],commands_verified=p['steps'],custom_single=12288,custom_joint=9216,exposed_plus_long_development=624,joint_direction_pp_ci95=h['halves','joint','B-L'],direction_minus_clean_pp_ci95=h['halves','extra','B-L'],label_minus_clean_pp_ci95=h['halves','extra','B-A'],posthoc_extra_omit_task_lower_above_zero='3/6',cpu_core_hours=c['cpu_core_hours'],gpu_hours=c['gpu_hours'],resource_scope=c['through'],cosmos_update=False,final_panel_access=False,archive_sha256=p['archive'],paper_sha256=p['study'])}
    summary=f"""
## {title}

已完成。六个任务共 22,128 次计分闭环，1,188 个物理起点，5,984,787 条命令已重算。单项自建扰动下，物体组相对手腕组从 1,839/2,304 到 2,150/2,304，相对保留沿线分量的对照提升 6.73 个百分点。384 个新起点上，两份互斥训练集平均的方向收益为 +8.72 [5.99, 11.33]，扣除 clean 为 +3.26 [0.26, 6.25] 个百分点。事后逐个删去任务，后者仅 3/6 次区间下限仍为正。整体换标签扣除 clean 的区间跨零。两批已暴露 Plus 开发子集的光照与纹理均为 42/48，腕部为 34/48 和 37/48。无完整基准或 Cosmos 增益结论。未访问保留评测集。至复核阶段分配 {c['cpu_core_hours']:.2f} CPU 核时与 {c['gpu_hours']:.4f} H100 小时，包含失败与恢复开销。

[报告]({F}/README.md) · [论文草稿]({F}/object_locations.pdf) · [逐例]({F}/cases.html) · [敏感性]({F}/sensitivity.md) · [复算包]({F}/results.zip) · [校验记录]({F}/receipt.json)
"""
    method=f"""
## {title}

保留双相机首帧 DINOv2 读出、任务编号和每步手腕反馈。对 clean 示范中两个主要搬运阶段做时间配准，每个任务拟合一个运动。执行时不检索示范。A 从手腕标签预测相对平均位置的位移。B 使用物体与目的地坐标以及训练平均偏移。L 把 B 投影到 A 所在直线。C 取同一直线上离 B 更近的等长向量。L 和 C 也使用 B 的信息。主要方向比较为 B 减 L。部署方案的整体标签比较为 B 减 A。所有组共用同一拟合下的运动模型。新起点以 64 个外观组配对，保持两份训练、全部六任务和 clean 同组。扣除 clean 后的额外收益对任务构成敏感。此方法与原 Cosmos 视频策略的单次修正分别报告。

[首阶段]({F}/protocol.md) · [新起点]({F}/combo_protocol.md) · [控制器]({F}/primitive.py) · [复算说明]({F}/GUIDE.md)
"""
    a,b,m=[root/k for k in ['RUN_PLAN.yaml','STATUS.md','METHOD_MAPPING.md']]
    d=yaml.safe_load(a.read_text());z='\n'+yaml.safe_dump(entry,allow_unicode=True,sort_keys=False)
    if name not in d:assert yaml.safe_load(a.read_text()+z)=={**d,**entry}
    else:assert d[name]==entry[name]
    for path,marker,extra in [(a,name,z),(b,title,summary),(m,title,method)]:
        if marker not in path.read_text():
            with path.open('ab')as f:f.write(extra.encode())
    assert yaml.safe_load(a.read_text())[name]==entry[name]and summary in b.read_text()and method in m.read_text()
    print('PASS registered',name)
if __name__=='__main__':main()