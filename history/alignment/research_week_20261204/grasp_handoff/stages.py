"""Link observations on identical reference trajectories, without inferring missing contacts."""
import csv,json
from pathlib import Path
from .model import HERE,W,read,sha

def run():
    checks=HERE/('CPU_'+str(read(HERE/'jobs.json')['clean']))
    late=W/'pre_release_geometry/contact_7560573';out=HERE/'stage_pairs.csv'
    data={r['episode']:r for t in range(10) for r in map(json.loads,(checks/f'task_{t}/audit.jsonl').read_text().splitlines())}
    last={r['episode']:r for t in range(10) for r in map(json.loads,(late/f'task_{t}/audit.jsonl').read_text().splitlines())}
    assert len(data)==len(last)==70
    for e,r in data.items():
        assert all(r[k]==last[e][k] for k in ('commands','initial','source','executed','success'))
    joined=[]
    for e,row in last.items():
        for key,event in row['release'].items():
            release=int(key);target=event['goal'][1]
            eligible=[q for q in data[e]['checks'] if q['target']==target and q['step']<release-24]
            follow=[x==3 for k,x in row['contacts'][key] if k<0];assert len(follow)==24
            held=any(all(follow[i:i+3]) for i in range(len(follow)-2))
            keyframe=eligible[-1] if eligible else None
            joined.append(dict(episode=e,source=row['source'],target=target,release=release,early_check=None if not keyframe else keyframe['step'],
                early_held=None if not keyframe else keyframe['recent'],early_flag=None if not keyframe else keyframe['narrow'],
                late_held=held,placed16=event.get('placed16'),whole=row['success']))
    with out.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(joined[0]));writer.writeheader();writer.writerows(joined)
    result={}
    for label,val in [('placed',True),('unplaced',False),('censored',None)]:
        group=[r for r in joined if r['placed16'] is val]
        counts={};missing=0
        for r in group:
            if r['early_held'] is None:missing+=1;continue
            key=('held' if r['early_held'] else 'no_contact')+'_to_'+('held' if r['late_held'] else 'no_contact')
            counts[key]=counts.get(key,0)+1
        result[label]=dict(events=len(group),no_preceding_eligible_check=missing,transitions=counts)
    (HERE/'stage_pairs.json').write_text(json.dumps(dict(verified_same_trajectories=70,source=sha(out),groups=result),indent=2));print(result)
if __name__=='__main__':run()
