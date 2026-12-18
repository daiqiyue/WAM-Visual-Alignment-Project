"""Compare change of native action K/V at identical observed start states."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

HERE=Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    receipt=json.loads((path/'completed.json').read_bytes())
    assert receipt['exact_first_action_hashes']==receipt['cases']==140 and receipt['matched_physical_pairs']==120
    assert receipt['protocol_sha256']==digest(HERE/'protocol.json')
    for f,h in receipt['output_sha256'].items():
        assert digest(path/f)==h
    def read(name):
        with (path/(name+'.csv')).open(newline='') as f:
            return list(csv.DictReader(f))
    scale={(r['task'],r['view']):float(r['between_clean_starts_RMS']) for r in read('clean_separation')}
    measurements={(r['case'],r['view']):r for r in read('cases')}
    images={r['case']:r for r in read('archived_inputs')}
    assert len(scale)==20 and len(measurements)==240 and len(images)==140
    return measurements,scale,images


def run(candidate):
    control=HERE/'mean_none_GPU_7546507'
    arm=candidate.name.split('_GPU_')[0]
    assert arm in ('mean_task','mean_teacher')
    a,ascal,images=load(control)
    b,bscal,other=load(candidate)
    assert a.keys()==b.keys() and images.keys()==other.keys()
    assert all(images[c]['observation_sha256']==other[c]['observation_sha256'] for c in images)
    rows=[]
    for k,r in a.items():
        s=b[k]
        assert all(r[f]==s[f] for f in ('category','clean','task','pixels_different'))
        case,view=k
        before=float(r['KV_RMS']);after=float(s['KV_RMS']);ix=r['task'],view
        assert ascal[ix]>0 and bscal[ix]>0
        rows.append(dict(case=case,view=view,category=r['category'],task=r['task'],
                         control_raw=before,candidate_raw=after,change_raw=after-before,
                         control_over_clean_pair=before/ascal[ix],candidate_over_clean_pair=after/bscal[ix],
                         change_over_clean_pair=after/bscal[ix]-before/ascal[ix],
                         control_success=int(r['ood_success']),candidate_success=int(s['ood_success'])))
    folder=HERE/(arm+'_vs_none')
    folder.mkdir(exist_ok=True)
    with (folder/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    lines=['# 扰动对动作头视觉输入的影响','',
           '每行是同一类的 40 个配对开局。前三个误差统计按各自策略，取该开局的扰动与配对 clean 的当前 K/V 均方根差。另报告按同任务两个 clean 开局的间距归一化后的配对变化中位数。','',
           '| 类型 | 相机 | 对照 RMS 中位数 | 候选 RMS 中位数 | 同案差中位数 | 候选更小 | 按 clean 间距归一化后的同案差 |',
           '|---|---|---:|---:|---:|---:|---:|']
    for cat in ['Light Conditions','Background Textures','Sensor Noise']:
        for view in ['external','wrist']:
            sel=[r for r in rows if r['category']==cat and r['view']==view]
            assert len(sel)==40
            m=lambda k:median(r[k] for r in sel)
            lines.append(f"| {cat} | {view} | {m('control_raw'):.3f} | {m('candidate_raw'):.3f} | {m('change_raw'):+.3f} | {sum(r['change_raw']<0 for r in sel)}/40 | {m('change_over_clean_pair'):+.3f} |")
    lines+=['','同一套扰动检验了两种策略的起始视觉输入。误差变小也可能来自表示尺度变化；同任务的 clean 间距由两个开局估计。闭环成功率需按策略实际执行数据独立比较。',
            '','[逐例](cases.csv)']
    (folder/'findings.md').write_text('\n'.join(lines)+'\n')
    (folder/'verified.json').write_text(json.dumps(dict(control=digest(control/'completed.json'),candidate=digest(candidate/'completed.json'),rows_sha256=digest(folder/'cases.csv'),pairs=120),indent=2))
    print((folder/'findings.md').read_text())


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
