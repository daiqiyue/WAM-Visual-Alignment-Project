"""Independently score frozen localization on the locked clean validation boxes."""

import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys

from v33.common import ROOT, digest, now, sha, write


BASE=Path(__file__).resolve().parent


def verify(job):
    end=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode,ElapsedRaw'],text=True).strip().split('|')
    assert end[:3]==[job,'COMPLETED','0:0']
    p=json.loads((BASE/'probe_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(ROOT/k)==v for k,v in p['source_sha256'].items())
    source=BASE/f'GPU_{job}/completed.json'
    a=json.loads(source.read_text())
    assert a['job']==job and a['plan']==p['identity_sha256'] and a['encoder_frozen'] and a['actual_images']==32
    assert a['new_policy_updates']==a['new_policy_rollouts']==a['Plus_images_read']==0
    compared=[]
    for row, planned in zip(a['rows'],[r for r in p['rows'] if r['split']=='validation'],strict=True):
        assert all(row[k]==v for k,v in planned.items())
        assert p['enrolled'][row['target']]==row['positive_templates'] and set(p['methods'])==set(row['centres'])
        assert all(0<=f<=256 for xy in row['centres'].values() for f in xy)
        box=row['label']
        if box is None:
            continue
        centre=((box[0]+box[2])/2,(box[1]+box[3])/2)
        error={k:math.dist(centre,xy) for k,xy in row['centres'].items()}
        hit={k:err<=p['hit_radius_pixels'] for k,err in error.items()}
        in_box={k:box[0]<=xy[0]<box[2] and box[1]<=xy[1]<box[3] for k,xy in row['centres'].items()}
        compared.append(dict(**row,centre_error_pixels=error,within_one_native_video_token=hit,predicted_in_box=in_box))
    assert len(compared)==18 and len(a['rows'])-len(compared)==p['validation_skipped_unlabelled']
    def aggregate(group):
        return {m:dict(cases=len(group),mean_centre_error_pixels=mean(r['centre_error_pixels'][m] for r in group),
                    hits=sum(r['within_one_native_video_token'][m] for r in group),boxed=sum(r['predicted_in_box'][m] for r in group))
                for m in p['methods']}
    full=aggregate(compared)
    by_target={t:aggregate([r for r in compared if r['target']==t]) for t in {r['target'] for r in compared}}
    dino,prior=full['dino_template'],full['phase_prior']
    qualifies=(dino['mean_centre_error_pixels']<prior['mean_centre_error_pixels'] and dino['hits']>=prior['hits']
               and dino['hits']/dino['cases']>=.80)
    output=BASE/'verified.json'
    assert not output.exists()
    write(output,dict(utc=now(),status='completed_independent_clean_box_readback',gpu_job=job,gpu_seconds=int(end[3]),
                      checkpoint_fit_or_rollouts=0,verified_source_sha256=sha(source),metrics=full,by_target=by_target,
                      qualified_for_broader_clean_labeling=qualifies,rows=compared,no_human_ground_truth=True))
    print(full,'qualified',qualifies)


if __name__=='__main__':
    verify(sys.argv[1])
