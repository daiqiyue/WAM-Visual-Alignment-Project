"""Read existing startup records; no model calls, training or new evaluation."""

from datetime import datetime,timezone
import json
from statistics import mean

from .common import ARMS,BASE,read,sha,write


def main():
    out=BASE/'training/GPU_7262336_attempt_0'
    p=read(BASE/'segmented_plan.json')
    path=out/'validation_10000.json'
    now=read(path)
    parent=read(p['initialization']['validation'])
    assert len(now['windows'])==len(parent['action'])==142
    assert [{k:r[k] for k in ('key','mae','first_four')} for r in now['windows']]==parent['action']
    assert now['action_mae']==parent['action_mae'] and now['first_four']==parent['first_four']
    report=dict(utc=datetime.now(timezone.utc).isoformat(),job='7262336',
          original_parent_physical_action_error_all142_exact=True,
          parent_validation_sha256=sha(p['initialization']['validation']),
          actual_startup_validation_sha256=sha(path),
          clean_validation_episodes=now['episodes'],new_rollouts=0,new_success_rates=None)
    qualified=read(BASE/'qualification_verified.json')['results'][ARMS[1]]
    later=out/'validation_10016.json'
    if later.exists():
        actual=read(later)
        indexed={r['index']:r for r in actual['windows']}
        q=qualified['validation']['windows']
        assert len(q)==20
        assert [indexed[r['index']] for r in q]==q
        report['qualification20_all_metrics_cold_reproduction_exact']=True
        report['actual_restored_validation_sha256']=sha(later)
        before={r['index']:r for r in now['windows']}
        report['same20_auxiliary_10000']=mean(before[r['index']]['auxiliary'] for r in q)
        report['same20_auxiliary_10016']=qualified['validation']['auxiliary']
        report['interpretation']='Two early validation points, not convergence or control improvement.'
    else:
        report['qualification20_all_metrics_cold_reproduction_exact']=None
        report['restored_validation_status']='not yet written'
    updates=out/'updates.jsonl'
    rows=[json.loads(x) for x in updates.read_text().splitlines()] if updates.exists() else []
    for actual,expected in zip(rows,p['schedule'][16:]):
        assert actual['step']==expected['index']+1 and actual['key']==expected['reference']['key']
        assert actual['weight']==p['alignment_weight']
    report['completed_main_updates_observed']=len(rows)
    report['latest_step_observed']=rows[-1]['step'] if rows else 10016
    if rows:
        assert rows[0]['gradient']['video_lora_gradient']>0 and rows[0]['gradient']['bridge_gradient']>0
        report['new_main_first_auxiliary_gradient_to_video_and_bridge_nonzero']=True
    write(BASE/'segmentation/actual_startup_verified.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
