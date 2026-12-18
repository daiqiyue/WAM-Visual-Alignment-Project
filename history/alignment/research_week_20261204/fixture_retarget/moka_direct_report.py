"""Check complete task-8 pairings and replay-invariant cases on the original panel."""

import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
W=HERE.parent


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    lock=W/'grasp_aware_retrieval/direct_plan_7573692/plan.json'
    proof=HERE/'moka_compose_7575023/verified.json'
    scope=HERE/'moka_direct_protocol.md'
    cuts={int(k):v for k,v in read(proof)['train_cuts'].items()}
    cases={i['case']['case_id']:i for i in read(lock)['cases'] if i['case']['task_index']==8}
    assert len(cases)==4
    done={}
    assets={}
    for cid,item in cases.items():
        orig=Path(item['base'])
        p=read(orig)
        if p['source'] not in cuts:
            assert sha(orig.parent/'actions.npy')==p['actions']
            done[cid]=dict(case=cid,category=item['case']['category'],source=p['source'],base=p['success'],
                           candidate=p['success'],reused=True,base_proof=str(orig))
            continue
        f,=sorted(HERE.glob(f'moka_direct_*/{cid}/verified.json'))
        r=read(f)
        assert r['clean_proof']==sha(proof) and r['protocol']==sha(scope) and r['plan']==sha(lock)
        assert r['case']==cid and r['reference']==str(orig) and r['cut']==cuts[p['source']]
        assert (r['base'],r['source'],r['initial'])==(p['success'],p['source'],p['initial'])
        for filename,key in [('metadata.json','metadata'),('initial_sim_state.npy','initial'),('actions.npy','actions')]:
            out=f.parent/filename
            assert sha(out)==r[key]
            if filename.endswith('.npy'):
                assets[str(out)]=r[key]
        assert read(f.parent/'metadata.json')['status']=='completed'
        done[cid]=dict(r,reused=False,case_proof=str(f))
    baseline=W/'scene_retrieval_alignment/results/cases.csv'
    with baseline.open(newline='') as f:
        complete=list(csv.DictReader(f))
    assert len(complete)==40 and set(done)=={r['case'] for r in complete if int(r['task'])==8}
    for row in complete:
        cid=row['case']
        category=row['category']
        orig=int(row['base'])
        cand=orig
        source='unchanged_other_task'
        if cid in done:
            assert done[cid]['base']==orig
            cand=done[cid]['candidate']
            source='same_policy_path' if done[cid]['reused'] else 'new_rollout'
        row.clear()
        row.update(case=cid,category=category,base=orig,candidate=cand,source=source)
    scores={}
    for group in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        part=[r for r in complete if (r['category']!='Clean' if group=='OOD' else r['category']==group)]
        scores[group]=dict(n=len(part),base=sum(r['base'] for r in part),candidate=sum(r['candidate'] for r in part),
                           gains=[r['case'] for r in part if r['candidate']>r['base']],
                           losses=[r['case'] for r in part if r['candidate']<r['base']])
    out=HERE/'moka_direct_results'
    out.mkdir(exist_ok=True)
    table=out/'cases.csv'
    with table.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(complete[0]))
        writer.writeheader()
        writer.writerows(complete)
    result=dict(scores=scores,task8=list(done.values()),new_scored_rollouts=sum(not r['reused'] for r in done.values()),
                assets=assets,cases=sha(table),original_table=sha(baseline),policy_scope='task8 exposed development only')
    (out/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print(scores)


if __name__=='__main__':
    main()
