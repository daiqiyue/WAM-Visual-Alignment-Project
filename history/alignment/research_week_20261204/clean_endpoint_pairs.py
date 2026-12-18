"""Compare the same 20 clean starts at the prespecified 20k endpoint."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from research_week_20261204.first_action_sensitivity.analyze import (
    ALIGN, STATE_FIELDS, csv_out, load, sha, trial,
)
from research_week_20261204.verified_development import verified


def run(arm):
    week = Path(__file__).resolve().parent
    lock = load(week/'research_manifest.json')['existing_fixed_experiment']
    protocol = load(ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json')
    assert lock['locked_development_protocol'] == protocol['identity_sha256']
    specs = {c['case_id']:dict(c,protocol=protocol['identity_sha256']) for c in protocol['cases']}
    clean = [cid for cid in specs if cid.startswith('clean_')]
    assert len(clean) == 20
    refs = {}
    policies = {a:verified(a,lock,list(specs),refs) for a in ('mean_none',arm)}
    rows = []
    for cid in clean:
        a,b = (trial(p[cid],specs[cid]) for p in policies.values())
        assert all(a[k] == b[k] for k in (*STATE_FIELDS,'external','wrist'))
        r,s = a['row'],b['row']
        assert all(r[k]==s[k] for k in ('case_id','init_state_id','task_index','policy_seed'))
        assert a['actions'].shape == b['actions'].shape == (8,7)
        delta = np.abs(a['actions'].astype(float)-b['actions'].astype(float))
        rows.append(dict(case=cid,task=r['task_index'],baseline_success=r['success'],candidate_success=s['success'],
                         baseline_steps=r['steps'],candidate_steps=s['steps'],steps_delta=s['steps']-r['steps'],
                         first_translation_MAE=float(delta[:,:3].mean()),first_rotation_MAE=float(delta[:,3:6].mean()),
                         first_gripper_different=bool(delta[:,6].any()),first_command_block_exact=not delta.any(),
                         baseline_video=r['video'],candidate_video=s['video']))
    joint = [r['steps_delta'] for r in rows if r['baseline_success'] and r['candidate_success']]
    result = dict(baseline_success=sum(r['baseline_success'] for r in rows),
                  candidate_success=sum(r['candidate_success'] for r in rows),
                  gained=[r['case'] for r in rows if r['candidate_success'] and not r['baseline_success']],
                  lost=[r['case'] for r in rows if r['baseline_success'] and not r['candidate_success']],
                  jointly_successful=len(joint),jointly_successful_median_steps_change=median(joint) if joint else None,
                  jointly_successful_faster=sum(x<0 for x in joint),jointly_successful_slower=sum(x>0 for x in joint),
                  jointly_successful_equal=sum(x==0 for x in joint),all20_mean_steps_change=mean(r['steps_delta'] for r in rows),
                  median_first_translation_MAE=median(r['first_translation_MAE'] for r in rows),
                  median_first_rotation_MAE=median(r['first_rotation_MAE'] for r in rows),
                  cases_first_gripper_different=sum(r['first_gripper_different'] for r in rows),
                  cases_first_eight_commands_exact=int(sum(r['first_command_block_exact'] for r in rows)))
    out = week/f'clean_{arm}_vs_mean_none'
    out.mkdir()
    csv_out(out/'cases.csv',rows)
    (out/'summary.json').write_text(json.dumps(dict(results=result,proofs=refs,script_sha256=sha(__file__),
        all_starts_both_images_state_and_seeds_paired=True,new_rollouts_by_analysis=0),indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm',choices=('mean_task','mean_teacher'))
    run(parser.parse_args().arm)
