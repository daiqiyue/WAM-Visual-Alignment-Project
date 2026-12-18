import hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
W=HERE.parent

def read(path):
    return json.loads(Path(path).read_bytes())

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def opening(pose):
    return abs(float(pose[6])-float(pose[7]))

def fit():
    root=W/'scene_visual/bank_7557976'
    old=W.parent/'v318_original_grasp_events';proof=read(old/'verified.json')
    tables={};minima=[];episodes=set();sources={}
    for t in range(10):
        directory=root/f'task_{t}';bank=directory/'library.npz';receipt=read(directory/'verified.json')
        assert sha(bank)==receipt['bank'];sources[str(bank)]=receipt['bank']
        labels,=old.glob(f'CPU_*_t{t}/completed.json')
        assert sha(labels)==proof['sources'][str(labels)]
        sources[str(labels)]=sha(labels);rows={v['episode']:v for v in read(labels)['rows']}
        with np.load(bank) as z:
            for e in receipt['train_ids']:
                r=rows[e];assert r['split']=='train' and e not in episodes;episodes.add(e)
                pose=z[f'e{e}_pose'];cmd=z[f'e{e}_cmd'][:,6]
                closed=np.convolve((cmd>0).astype(int),np.ones(8,dtype=int),'valid')[:-1]==8
                if closed.any():minima.append(np.abs(pose[8:,6]-pose[8:,7])[closed].min())
                earliest={}
                for v in r['labels']:
                    name=v['target'];earliest[name]=min(earliest.get(name,len(cmd)),v['contact_step'])
                windows={}
                for target,c in earliest.items():
                    start=((c+8+7)//8)*8
                    for k in (start,start+8):
                        if k>=len(cmd) or not (cmd[k-4:k]>0).all():continue
                        windows.setdefault(k,[]).append(dict(target=target,contact=c,donor_open=opening(pose[k])))
                tables[str(e)]={k:v[0] for k,v in windows.items() if len(v)==1}
    assert len(episodes)==308
    low=float(np.quantile(minima,.01))
    for qs in tables.values():
        for row in qs.values():row['eligible']=row['donor_open']>=low+.006
    out=HERE/'fit';out.mkdir()
    p=out/'policy.json'
    p.write_text(json.dumps(dict(floor=low,tables=tables),separators=(',',':')))
    info=dict(episodes=len(episodes),narrow_reference_episodes=len(minima),floor=low,
        annotated=sum(bool(v) for v in tables.values()),eligible=sum(any(x['eligible'] for x in v.values()) for v in tables.values()),
        checks=sum(x['eligible'] for v in tables.values() for x in v.values()),sources=sources,
        protocol=sha(HERE/'protocol.md'),code=sha(__file__),assets={str(p):sha(p)})
    (out/'verified.json').write_text(json.dumps(info,indent=2))
    print({k:v for k,v in info.items() if k not in ('sources','assets')})

def load_policy():
    p=HERE/'fit/policy.json';s=read(p.parent/'verified.json')
    assert sha(p)==s['assets'][str(p)] and sha(__file__)==s['code'] and sha(HERE/'protocol.md')==s['protocol']
    return read(p)

def flag(row,low,pose):
    return row['eligible'] and opening(pose)<.5*(low+row['donor_open'])

if __name__=='__main__':fit()
