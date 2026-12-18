from pathlib import Path
import json,hashlib,yaml
D=Path(__file__).resolve().parent
W=D.parents[3]
assert W.name=='Conv_AI'
def read(n):return json.loads((D/n).read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
z=D/'site_value.zip';r=(D/'archive_receipt.txt').read_text();h=sha(z)
assert h in r and 'PASS private archive'in r and 'all 5 control outputs'in r
assert 'COMPLETED' in (D/'packaging.psv').read_text()and 'gpu'not in (D/'packaging.psv').read_text().lower()
for row in (D/'SHA256SUMS').read_text().splitlines():
    v,k=row.split('  ',1)
    if k!='weight_features.zip':assert sha(D/k)==v,k
x=read('full_summary.json');e=read('endpoints.json')['edited'];g=read('geometry.json')['validation'];c=read('controls.json')
assert not x['launch']and e['counts']['wrist_ok']==3354 and g['count']['beyond']==128
key='site_value_20261214'
name='2026-12-14 · 连续物体位置与离散动作选择'
a=W/'RUN_PLAN.yaml';b=W/'STATUS.md';d=W/'METHOD_MAPPING.md'
before=yaml.safe_load(a.read_text())
doc={key:dict(status='completed',phase='offline',scope='six LIBERO-10 transfer tasks',inputs='clean training only',train_episodes=186,validation_episodes=42,controlled_trials=168,success_wrist=131,success_equal=133,pass_prediction=False,new_rollouts=0,per_site_developer_success=None,whole_layout_exploratory=dict(edited_wrist=3354,edited_equal=3326,conditions=4608,physical_starts=768),proposal_evaluation='not run',untouched_reserved_cases=306,gpu_hours=0,archive=str(z),sha256=h,report=str(D/'study.pdf'))}
da='\n'+yaml.safe_dump(doc,sort_keys=False,allow_unicode=True)
db=f"""
## {name}

186 条训练示范，42 条验证。连续定位把水平平方误差从 56.56 降至 30.66 mm²。只准在旧坐标中逐处选择，131/168 次成功，Equal 为 133/168。效果预测未超过预测零影响，未启动新模拟。128/168 组的新连续坐标在计划手腕误差上优于全部旧组合，尚未执行这些新坐标。自建开发面板整组切换分析在查看后追加，三类扰动 3354/4608 对 3326/4608，差 +0.61 个百分点 [−0.02, +1.24]。不作正式 OOD 收益结论。306 个预留案例未打开。

[中文说明]({D}/README.md) · [英文稿]({D}/study.pdf) · [复核]({D}/archive_receipt.txt)
"""
dd=f"""
## {name}

冻结两套图像定位器，在每个定位子集另拟合直接回归。利用双视角位置分布、回归值和先验预测连续坐标相对中点的残差。将残差与逐个切换位置对示范手腕轨迹的影响作内积，以训练任务留一方式校准为成败变化的一半。按验证示范和物理开局配对。真实布局仅用于受控参考动作选择、训练标签与事后诊断。对整组切换、其他开局决定和连续坐标的对照只作探索。未改变原 Cosmos 动作头协议。

[协议]({D}/protocol.md) · [代码]({D}/value.py) · [误差基线]({D}/sanity.py) · [复核]({D}/REPLAY.md)
"""
if key in before:
    assert before[key]==doc[key]and all(name in p.read_text()for p in (b,d))
else:
    assert all(name not in p.read_text()for p in (b,d))
    assert yaml.safe_load(a.read_text()+da)=={**before,**doc}
    for p,s in [(a,da),(b,db),(d,dd)]:
        raw=p.read_bytes()
        with p.open('ab')as file:file.write(s.encode())
        assert p.read_bytes()==raw+s.encode()
    assert yaml.safe_load(a.read_text())=={**before,**doc}
print('PASS registered',key,h)
