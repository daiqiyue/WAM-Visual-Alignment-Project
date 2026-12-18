"""Register only this completed private research experiment in the project ledger."""
from pathlib import Path
import csv,json,hashlib,yaml,zipfile
D=Path(__file__).resolve().parent
W=D.parents[3]
assert W.name=='Conv_AI' and D.name=='continuous_xy_20261214'
def read(n):return json.loads((D/n).read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
z=D/'continuous_xy.zip'
receipt=(D/'archive_receipt.txt').read_text()
h=sha(z)
assert 'SHA256 '+h in receipt and 'PASS verified private archive' in receipt
assert 'verified 29 exact outputs' in receipt and 'verified 14 supplementary outputs' in receipt
slurm=(D/'packaging.psv').read_text().strip().split('|')
assert len(slurm)==8 and slurm[1]=='COMPLETED' and slurm[3]=='0:0' and 'gpu' not in slurm[5] and slurm[7]=='cx-cpu'
with zipfile.ZipFile(z)as bundle:
    assert bundle.read('continuous_xy/SHA256SUMS')==(D/'SHA256SUMS').read_bytes()
    expected={k:v for v,k in [line.split('  ',1)for line in (D/'SHA256SUMS').read_text().splitlines()]}
    assert len(expected)+1==len(bundle.namelist())
    for name in ('README.md study.pdf study.md study.html viewer.html five_arms.csv five_contrasts.csv five_tasks.csv projection_strata.csv protocol.md blend_plan.md fresh_replay.json supplement_replay.json verification.json projection/audit.json transfer/audit.json register.py cost.json').split():
        assert sha(D/name)==expected[name],name
for name,n in [('fresh_replay.json',29),('supplement_replay.json',14)]:
    rec=read(name)
    assert len(rec['results'])==n and all(expected[k]==v for k,v in rec['results'].items())
r=[read(n)for n in ['verification.json','transfer/audit.json','projection/audit.json']]
assert sum(m['steps']for m in r)==8312533 and all(m['max_command_error']==0 for m in r)
assert [m['trials']for m in r]==[18432,6144,6144]
with open(D/'five_arms.csv')as f:
    numbers={t['part']:{k:int(v)for k,v in t.items()if k!='part'}for t in csv.DictReader(f)}
assert numbers['edited']==dict(n=4608,equal=3381,kernel=3639,continuous=3791,excluded=3817,projected=3707)
assert numbers['clean']==dict(n=1536,equal=1283,kernel=1332,continuous=1388,excluded=1375,projected=1355)
key=D.name
name='2026-12-15 · 连续平面坐标修正与示范迁移的闭环对照'
a=W/'RUN_PLAN.yaml';b=W/'STATUS.md';d=W/'METHOD_MAPPING.md'
before=yaml.safe_load(a.read_text())
cost=read('cost.json')
doc={key:dict(status='completed',phase='paired development simulations',scope='six LIBERO-10 tasks, custom resets, exposed LIBERO-Plus visuals',train_episodes=186,prior_validation_episodes=42,new_model_updates=0,physical_starts=768,overlapping_fits=2,primary_comparison='continuous minus equal, edited success',primary_trials=18432,supplementary_trials=12288,unscored_duplicates=30,control_commands_verified=8312533,success=numbers,supplementary_arms=['excluded','projected'],untouched_reserved_cases=306,unseen_appearance_evaluation='not run',gpu_hours=cost['gpu_h'],cpu_core_hours_before_packaging=cost['cpu_h'],private_packaging_job=slurm[0],archive=str(z),sha256=h,report=str(D/'study.pdf'))}
da='\n'+yaml.safe_dump(doc,sort_keys=False,allow_unicode=True)
db=f"""
## {name}

主实验及两项探索性对照已完成。768 个新起点，18,432 次主实验和 12,288 次补充执行，30 次一致性复核不计分。三种已知扰动合计，Continuous 为 3791/4608，Equal 为 3381/4608，Kernel 为 3639/4608。相对 Kernel 增加 3.30 个百分点 [2.15, 4.47]，干净环境增加 3.65 个百分点。按物理起点配对。去除本任务的共享校准标签后为 3817/4608，限制为三种估计的最近凸组合后为 3707/4608。平均控制效果提升，针对新扰动的额外收益仍待独立检验。保留的 306 个案例未使用。复核 8,312,533 条动作和 43 份重算结果。

[中文说明]({D}/README.md) · [英文稿]({D}/study.pdf) · [交互案例]({D}/viewer.html) · [复核]({D}/archive_receipt.txt)
"""
dd=f"""
## {name}

冻结 DINOv2 双相机特征和既有定位读出，沿用 186 条干净训练示范。在原始头与 Equal 的平面位置中点上预测连续残差，直接改变已选示范的腕部目标。每八个命令根据实测腕部姿态纠偏。同一输入保持动作库检索结果、高度、夹爪、终止规则和初始状态一致。强基线用局部描述符直接回归坐标。探索对照分别排除本任务对共享七系数校准器的标签贡献，或在预测路径上约束每处为三个头的凸组合。真实坐标只用于历史训练和事后诊断。几何下界不能约束成功率。独立于 Cosmos 动作头和正式评测。

[主协议]({D}/protocol.md) · [校准对照]({D}/transfer/plan.md) · [几何分析]({D}/assay.py) · [投影执行]({D}/projection/plan.md) · [重算]({D}/REPLAY.md)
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
