"""Summarize context and prediction reach for the frozen hand-lag indicator."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys


def run(out):
    data=[]
    assets={}
    for t in range(10):
        p=out/f'task_{t}/trials.json'
        rows=json.loads(p.read_text())
        assert len(rows)==8
        data.extend(rows)
        assets[str(p)]=sha256(p.read_bytes()).hexdigest()
    assert len(data)==80 and len({r['case'] for r in data})==40
    summaries={}
    events=[]
    for arm in ('base','relation'):
        cohort=[r for r in data if r['arm']==arm]
        q=[(r,e) for r in cohort for e in r['events']]
        losses=[(r,e) for r,e in q if e['sustained_loss'] is not None]
        opportunities=[(r,e,k) for r,e in q for k in e['checks'] if k['stable_before']]
        summaries[arm]=dict(
            episodes=len(cohort),success=sum(r['success'] for r in cohort),windows_reached=len(q),
            windows_released=sum(e['observed_release'] for _,e in q),
            coherent_acquisition=sum(e['moved'] for _,e in q),
            losses=len(losses),drop_proxies=sum(e['down_cm']>=1 for _,e in losses),
            alarm_in_intact_window=sum(any(k['alarm'] and k['stable_before'] for k in e['checks'])
                                       for _,e in q if e['sustained_loss'] is None and e['observed_release']),
            losses_any_prior_alarm=sum(any(k['alarm'] and k['stable_before'] for k in e['checks']) for _,e in losses),
            stable_checkpoints=len(opportunities),
            next_chunk_confusion={
                'alarm_loss':sum(k['alarm'] and k['onset_next_chunk'] for _,_,k in opportunities),
                'alarm_no_loss':sum(k['alarm'] and not k['onset_next_chunk'] for _,_,k in opportunities),
                'quiet_loss':sum(not k['alarm'] and k['onset_next_chunk'] for _,_,k in opportunities),
                'quiet_no_loss':sum(not k['alarm'] and not k['onset_next_chunk'] for _,_,k in opportunities),
            })
        for r,e in q:
            events.append(dict(case=r['case'],arm=arm,donor=r['donor'],success=r['success'],
                **{k:v for k,v in e.items() if k!='checks'},
                check_count=len(e['checks']),alarm_steps=','.join(str(k['step']) for k in e['checks'] if k['alarm']),
                preloss_alarm_steps=','.join(str(k['step']) for k in e['checks'] if k['alarm'] and k['stable_before'])))
    p=out/'events.csv'
    with p.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(events[0]))
        writer.writeheader()
        writer.writerows(events)
    d=dict(scores=summaries,unique_action_sequences=len({(r['case'],r['actions']) for r in data}),
           checksum=sha256(p.read_bytes()).hexdigest(),assets=assets)
    (out/'verified.json').write_text(json.dumps(d,indent=2)+'\n')
    print({k:v for k,v in d.items() if k!='assets'},flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
