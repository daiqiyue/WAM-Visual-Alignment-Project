import sys,json
from pathlib import Path
def run(out):
    rows=[json.loads((out/f'task_{t}'/'records.json').read_bytes()) for t in range(10)]
    parts=[v for q in rows for v in q['episodes']]
    assert len(parts)==len(set(e for e,s in parts))==378 and sum(s=='train' for e,s in parts)==308
    events=[v for q in rows for v in q['events']]
    counts={s:{label:len({e['episode'] for e in events if e['split']==s and e['label']==label}) for label in ('placed','unplaced','transition')} for s in ('train','validation')}
    diverse=sum(all(any(e['task']==t and e['split']=='train' and e['label']==lab for e in events) for lab in ('placed','unplaced')) for t in range(10))
    eligible=diverse>=3 and all(counts[s][lab]>=n for s,n in [('train',12),('validation',5)] for lab in ('placed','unplaced'))
    d=dict(demonstrations=378,triggers=sum(r['releases'] for r in rows),censored=sum(r['censored'] for r in rows),object_release_labels=len(events),episodes_by_label=counts,tasks_with_both_train_classes=diverse,eligible_for_image_registration=eligible)
    (out/'verified.json').write_text(json.dumps(d,indent=2));print(d)
if __name__=='__main__':run(Path(sys.argv[1]))
