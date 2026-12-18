from pathlib import Path
import hashlib,json,csv,zipfile,yaml
D=Path(__file__).resolve().parent
W=D.parents[4]
assert W.name=='Conv_AI' and D.name=='appearance_transfer_20261215'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for c in iter(lambda:f.read(1048576),b''):h.update(c)
    return h.hexdigest()
def get(n):return json.loads((D/n).read_text())
z=D/'appearance_transfer.zip'
h=digest(z)
r=(D/'archive_receipt.txt').read_text()
assert 'PASS verified private archive'in r and 'SHA256 '+h in r
s=(D/'packaging.psv').read_text().strip().split('|')
assert len(s)==8 and s[1]=='COMPLETED'and s[3]=='0:0'
with zipfile.ZipFile(z)as compressed:
    entries=compressed.read('appearance_transfer/SHA256SUMS')
    assert entries==(D/'SHA256SUMS').read_bytes()
    index={n:v for v,n in (r.split('  ',1)for r in entries.decode().splitlines())}
    assert len(index)+1==len(compressed.namelist())
    for n in ('README.md register.py protocol.md swap/plan.md study.pdf study.md study.html replay.json dashboard.html audit.json findings.json all_comparisons.csv cost.json').split():
        assert digest(D/n)==index[n]
    assert len(get('replay.json')['outputs'])==24 and all(index[k]==v for k,v in get('replay.json')['outputs'].items())
def claim(q):return f"{q['pp']:+.2f} [{q['lower']:+.2f}, {q['upper']:+.2f}]"
u=get('findings.json')
e=u['edited'];c=u['clean'];d=u['primary']
assert u['blocks']==32 and u['trials']==12288 and get('audit.json')['count']==18432
with (D/'all_comparisons.csv').open()as f:
    x,y=[r for r in csv.DictReader(f)if r['scope']=='edited'and 'exchanged'in (r['left'],r['right'])]
assert int(x['left_success'])==e['continuous'] and int(y['right_success'])==e['kernel'] and x['right_success']==y['left_success']
key='object_location_appearance_transfer_20261215'
entry={key:dict(status='completed',scope='custom light, procedural table and camera changes outside the benchmark',num_blocks=32,tasks=[0,1,4,5,6,7],new_starts=768,existing_clean_train_demos=186,new_training_updates=0,scored_primary=12288,scored_mechanistic=6144,unscored_duplicates=18,edited=e,clean=c,edited_minus_clean=d,criterion=u['criterion'],exchanged_edited_success=int(x['right_success']),commands_checked=get('audit.json')['controls'],byte_identical_outputs=24,untouched_reserved_cases=306,allocated_gpu_hours=get('cost.json')['allocated_gpu_h'],allocated_cpu_core_hours_before_packaging=get('cost.json')['allocated_cpu_core_h'],private_packaging_job=s[0],report=str(D/'study.pdf'),archive=str(z),sha256=h)}
name='2026-12-15 · 新外观下的位置修正与场景交换'
decision='通过预先指定的双区间标准。'if u['criterion']else '未通过预先指定的额外鲁棒性标准。'
status=f"""
## {name}

冻结旧模型。自建的 32 组外观跨 6 个任务、768 个新物理起点。扰动执行 Continuous {e['continuous']}/4608，Kernel {e['kernel']}/4608，差 {claim(e)} 个百分点。干净差 {claim(c)}。主检验为扰动差减干净差，{claim(d)} 个百分点。{decision}附加交换对照在扰动下为 {x['right_success']}/4608。18 次重复检查不计分，保留 306 个预留案例未访问。未重新训练、变更旧结果或写入课程共享区。

[中文说明]({D}/README.md) · [英文稿]({D}/study.pdf) · [逐例查看]({D}/dashboard.html) · [归档校验]({D}/archive_receipt.txt)
"""
method=f"""
## {name}

每组包括两盏灯的参数、周期桌面材质及外部相机噪声模型。固定 Continuous 和 Kernel、186 条干净示范与两套互补划分。相同起点采用共同的示范、控制器和夹爪时序，整组重采样。补充干预在同组、任务、扰动和划分的两个起点之间交换整个平面修正量 C − K，验证修正量分布不变而归属改变后的控制效果。交换对照依赖第二个场景，只用于诊断。分别核验位置误差的配对内积和腕部目标误差的共享项与变动项。自建测试与既往 LIBERO-Plus 子集分开汇报。

[预定主检验]({D}/protocol.md) · [交换干预]({D}/swap/plan.md) · [计算]({D}/metric.py) · [复核]({D}/REPLAY.md)
"""
a=W/'RUN_PLAN.yaml';b=W/'STATUS.md';c=W/'METHOD_MAPPING.md'
before=yaml.safe_load(a.read_text())
if key not in before:
    da='\n'+yaml.safe_dump(entry,sort_keys=False,allow_unicode=True)
    assert yaml.safe_load(a.read_text()+da)=={**before,**entry}
    assert all(name not in q.read_text()for q in (b,c))
    for target,addon in [(a,da),(b,status),(c,method)]:
        init=target.read_bytes()
        with target.open('ab')as f:f.write(addon.encode())
        assert target.read_bytes()==init+addon.encode()
assert yaml.safe_load(a.read_text())[key]==entry and status in b.read_text()and method in c.read_text()
print('PASS registered',key,h)
