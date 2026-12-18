"""Check whether two policies that both fail also fail on the same physical goal."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def compare(candidate):
    tables = {}
    for name in {'controls', 'teacher' if candidate == 'mean_teacher' else 'controls'}:
        folder = HERE / (name + '_report')
        rec = json.loads((folder/'verified.json').read_text())
        file = folder/'cases.csv'
        assert hashlib.sha256(file.read_bytes()).hexdigest() == rec['outputs']['cases.csv']
        for row in read_csv(file):
            arm,cid=row['arm'],row['case']
            assert cid not in tables.setdefault(arm,{})
            tables[arm][cid]=row
    a,b=tables['mean_none'],tables[candidate]
    assert a.keys()==b.keys() and len(a)==40
    count=Counter()
    rows=[]
    for cid in sorted(a):
        left,right=a[cid],b[cid]
        assert left['clean']==right['clean']
        scores = int(left['background_success']),int(right['background_success'])
        if scores==(0,0):
            count['both_failed']+=1
            if left['missing_goals']==right['missing_goals']:
                count['same_missing_set']+=1
            if left['earliest_goals'] and right['earliest_goals']==left['earliest_goals']:
                count['shared_earliest_goal']+=1
                if left['earliest_stages']==right['earliest_stages']:
                    count['shared_goal_and_stage']+=1
        elif scores==(1,1):
            count['both_success']+=1
        elif scores==(0,1):
            count['new_success']+=1
        else:
            count['lost_success']+=1
        rows.append(dict(case=cid,clean_start=left['clean'],control_success=scores[0],candidate_success=scores[1],
                         control_missing=left['missing_goals'],candidate_missing=right['missing_goals'],
                         control_earliest=left['earliest_goals'],candidate_earliest=right['earliest_goals'],
                         control_stage=left['stage'],candidate_stage=right['stage']))
    result=HERE/(candidate+'_vs_control')
    result.mkdir(exist_ok=True)
    with (result/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    content=dict(candidate=candidate, matched_cases=40, counts=count,
                 paired_rows_sha256=hashlib.sha256((result/'cases.csv').read_bytes()).hexdigest())
    (result/'verified.json').write_text(json.dumps(content,indent=2))
    print(json.dumps(content))


if __name__=='__main__':
    compare(sys.argv[1])
