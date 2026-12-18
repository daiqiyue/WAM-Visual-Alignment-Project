"""Independently audit the local residual qualification and matched control."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess


BASE=Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    registration=read(BASE/'qualification_submission.json')
    job=registration['GPU_job']
    state=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode,ElapsedRaw'],text=True).strip().split('|')
    assert state[:3]==[job,'COMPLETED','0:0']
    assert all(sha(BASE/name)==value for name,value in registration['sha'].items())
    source=BASE/f'GPU_{job}/completed.json'
    report=read(source)
    frozen=report['frozen']
    assert all(abs(mean(value['rows'])-value['mean']) < 1e-12 and len(value['rows'])==124 for value in frozen.values())
    spatial_beats_pose=all(frozen['local'][field]<frozen['pose'][field] for field in ('mean','median'))
    result=dict(utc=datetime.now(timezone.utc).isoformat(),job=job,GPU_seconds=int(state[3]),status=report['status'],
                frozen={name:{k:v for k,v in values.items() if k!='rows'} for name,values in frozen.items()},
                stored_source_sha256=sha(source),new_rollouts=0)
    if report['status']=='frozen_local_features_did_not_beat_pose':
        assert not spatial_beats_pose and report['updates']==report['rollouts']==0
        result.update(eligible_for_matched_training=False)
    else:
        assert report['status']=='complete_clean_spatial_residual_qualification' and spatial_beats_pose
        assert report['updates']==256 and report['rollouts']==report['Plus_frames']==report['persistent_models']==0
        vr=BASE.parent/'v143_spatial_grasp_policy/GPU_7196720/completed.json'
        old=read(vr)['results']['detached']['updates']
        expected=tuple((r['step'],r['key'],r['action'],r['video']) for r in old)
        summary={}
        for arm,item in report['results'].items():
            assert item['exact_checkpoint_roundtrip'] and len(item['updates'])==128
            assert sum(row['auxiliary'] is not None for row in item['updates'])==32
            indices=[(r['step'],r['key']) for r in item['updates']]
            assert indices==[r[:2] for r in expected]
            checks=item['gradient']
            assert (checks['auxiliary_video_LoRA_norm']>0.)==checks['direct_current_wrist_only']==(arm=='aligned')
            if arm=='detached':
                assert tuple((r['step'],r['key'],r['action'],r['video']) for r in item['updates'])==expected
            validation=item['validation']
            actions=validation['actions']
            assert [r['key'] for r in actions['rows']]==[r['key'] for r in report['initial_actions']['rows']]
            assert all(actions[f]==mean(r[f] for r in actions['rows']) for f in ('mae','first_four'))
            summary[arm]=dict(action_mae=actions['mae'],first_four=actions['first_four'],geometry=validation['geometry']['mean'])
        control,candidate=(summary[k] for k in ('detached','aligned'))
        stable=all(candidate[k]<=1.05*control[k] for k in ('action_mae','first_four'))
        result.update(summary=summary,exact_historical_action_video_prefix=128,historical_prefix_sha256=sha(vr),
                      eligible_for_matched_training=stable and candidate['geometry']<control['geometry'])
    path=BASE/'verified.json'
    with path.open('x') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(result,flush=True)


if __name__=='__main__':
    run()
