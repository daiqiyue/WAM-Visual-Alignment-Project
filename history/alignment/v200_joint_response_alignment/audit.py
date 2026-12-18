"""Independently check actual matched updates and the held-out candidate metrics."""

import json
import sys

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v173_full_motion_alignment.production import compare_clean

from .qualification import ARMS, BASE, STEPS, checked
from v195_clean_action_response import screen as physical


def main(job):
    slurm_done(job)
    plan=checked()
    directory=BASE/f'GPU_{job}'
    report=physical.read(directory/'completed.json')
    initial=physical.read(directory/'initial.json')
    assert report['job']==job and report['plan']==initial['plan']==plan['identity_sha256']
    assert report['only_original_clean'] and report['policy_deployment_unchanged']
    assert report['actual_training_updates']==STEPS*2 and report['shared_writes']==report['new_rollouts']==0
    assert initial['max_reference_prediction_error']<2e-6 and initial['actual_clean_draws']==876
    actual={}
    hashes={}
    for arm in ARMS:
        record=report['arms'][arm]
        assert all(record['recovery'].values()) and record['updates']==STEPS
        path=directory/f'{arm}_updates.jsonl'
        assert sha(path)==record['trace_sha256']
        hashes[str(path)]=sha(path)
        with path.open() as f:
            rows=[json.loads(line) for line in f]
        assert len(rows)==STEPS
        for row,locked in zip(rows,plan['schedule'],strict=True):
            assert row['step']==locked['index']+1 and row['key']==locked['reference']['key']
            assert (locked['label'] is None)==(row['auxiliary'] is None)
            if arm=='matched_native':
                assert {k:row[k] for k in ('key','action','video')}==locked['reference']
        checks=[r['gradient'] for r in rows if r['gradient'] is not None]
        if arm=='matched_native':
            assert not checks and record['gradient'] is None
        else:
            assert checks==[record['gradient']] and checks[0]['video_lora_gradient']>0
            assert checks[0]['only_current_visible_tokens_direct']
        actual[arm]=record['validation']
    assert all(len(a['action'])==142 and len(a['motion'])==876 for a in actual.values())
    result=compare_clean(*(actual[arm] for arm in ARMS))
    assert result==report['experiment']
    moving=result['motion']['moving']; still=result['motion']['still']
    admissible=(moving['aligned']<moving['matched'] and still['aligned']<=1.05*still['matched'] and
                all(x['aligned']<=1.05*x['matched'] for x in result['action'].values()))
    output=BASE/'verified.json'
    assert not output.exists()
    write(output,dict(utc=now(),job=job,source=sha(directory/'completed.json'),plan=plan['identity_sha256'],
         training_steps_per_arm=STEPS,all_matched_baseline_steps_exact=True,restore_exact=True,
         gradient=report['arms']['joint_response']['gradient'],result=result,
         short_clean_gate=bool(admissible),trace_sha256=hashes,new_rollouts=0,shared_writes=0))
    print(result,admissible,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
