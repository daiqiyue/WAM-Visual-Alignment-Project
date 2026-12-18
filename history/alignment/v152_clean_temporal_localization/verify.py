"""Score newly held-out late frames without feeding labels into the tracker."""

import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys

from v33.common import ROOT, digest, now, sha, write


BASE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def verify(job):
    terminal=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode,ElapsedRaw'],text=True).strip().split('|')
    assert terminal[:3]==[job,'COMPLETED','0:0']
    p, tracks, boxes=(read(BASE/f) for f in ('plan.json','tracks.json','late_boxes.json'))
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(ROOT/f)==expected for f,expected in p['sources'].items())
    clip_count=sum(len(r['frames']) for r in tracks['rows'])
    origins={row['id']:row for row in tracks['rows']}
    source=BASE/f'GPU_{job}/completed.json'
    d=read(source)
    assert d['plan']==p['identity_sha256'] and d['job']==job and d['original_frame_count']==clip_count+16
    assert d['Plus_images_read']==d['training_updates']==d['rollouts']==0
    assert len({(r['id'],r['target']) for r in d['rows']})==len(d['rows'])==15
    scored=[]
    for r in d['rows']:
        ref=origins[r['id']]
        assert all(r[k]==ref[k] for k in ('frames','episode','task')) and r['target'] in ref['targets']
        assert set(r['endpoints'])==set(p['methods']) and r['trajectory'][-1]==r['endpoints']['causal_track']
        assert all(math.dist(x,y)<=p['track_radius_pixels'] for x,y in zip(r['trajectory'][:-1],r['trajectory'][1:],strict=True))
        bounds=boxes['boxes'][r['id']][r['target']]
        if bounds is not None:
            u,v,w,h=bounds
            label=((u+w)/2,(v+h)/2)
            err={k:math.dist(label,xy) for k,xy in r['endpoints'].items()}
            scored.append(dict(**r,bounds=bounds,errors=err,reverse_check_returned_within_one_token=
                                r['reverse_start_distance']<=p['hit_radius_pixels']))
    assert len(scored)==12 and all(r['target']!='alphabet_soup' for r in scored)

    def metrics(group):
        return {method:dict(cases=len(group),mae_pixels=mean(r['errors'][method] for r in group),
                            within_one_token=sum(r['errors'][method]<=p['hit_radius_pixels'] for r in group))
                for method in p['methods']}

    full=metrics(scored)
    grouped={tag:metrics([r for r in scored if r['target']==tag]) for tag in sorted({r['target'] for r in scored})}
    candidate=full['causal_track']
    qualifies=(candidate['mae_pixels']<min(full[m]['mae_pixels'] for m in ('phase_prior','single_frame_dino'))
               and candidate['within_one_token']>=full['phase_prior']['within_one_token']
               and candidate['within_one_token']/candidate['cases']>=.8)
    stable=[r for r in scored if r['reverse_check_returned_within_one_token']]
    dst=BASE/'verified.json'
    assert not dst.exists()
    write(dst,dict(utc=now(),job=job,seconds=int(terminal[3]),scope='12 independent clean visible late targets, four tasks',
                   qualified=qualifies,metrics=full,by_target=grouped,reversible_cases=len(stable),
                   reversible_subset=metrics(stable) if stable else None,source_sha256=sha(source),rows=scored))
    print(full,grouped,'reversible',len(stable),'qualified',qualifies,flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
