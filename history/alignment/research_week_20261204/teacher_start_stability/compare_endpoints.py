"""Join archived drift and outcome measurements for each start, without additional policy calls."""
import argparse
import csv
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import median

from research_week_20261204.verified_development import load, sha

HERE = Path(__file__).resolve().parent
DRIFT = HERE.parent/'endpoint_visual_drift'
TARGET = HERE/'GPU_7547653'
JOBS = {'mean_none':'7546507','mean_task':'7545992','mean_teacher':'7545994'}


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def source(folder):
    proof=load(folder/'completed.json')
    assert all(sha(folder/f)==h for f,h in proof['output_sha256'].items())
    return proof


def write(path, data):
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def main(baseline_only):
    lock = load(HERE/"endpoint_plan.json")
    assert all(sha(Path(path)) == h for path,h in lock["source_hashes"].items())
    target_proof=source(TARGET)
    assert target_proof['cases']==140 and target_proof['encoded_camera_clips']==280
    target={(r['case'],r['view']):r for r in rows(TARGET/'cases.csv')}
    assert len(target)==240
    arms=['mean_none'] if baseline_only else list(JOBS)
    observations=None
    all_arms={}
    proofs={str(TARGET/'completed.json'):sha(TARGET/'completed.json')}
    for arm in arms:
        folder=DRIFT/f'{arm}_GPU_{JOBS[arm]}'
        proof=source(folder)
        assert proof['job']==JOBS[arm] and proof['arm']==arm and proof['matched_physical_pairs']==120 and proof['exact_first_action_hashes']==140
        assert proof['protocol_sha256']==sha(DRIFT/'protocol.json')
        proofs[str(folder/'completed.json')]=sha(folder/'completed.json')
        obs={r['case']:r['observation_sha256'] for r in rows(folder/'archived_inputs.csv')}
        if observations is None: observations=obs
        assert obs==observations and len(obs)==140
        raw={(r['case'],r['view']):r for r in rows(folder/'cases.csv')}
        scales={(r['task'],r['view']):float(r['between_clean_starts_RMS']) for r in rows(folder/'clean_separation.csv')}
        assert len(scales)==20 and min(scales.values())>0 and raw.keys()==target.keys()
        for key,r in raw.items():
            assert all(r[k]==target[key][k] for k in ('task','category','view','clean'))
            r['shift']=float(r['KV_RMS'])
            r['scale']=scales[r['task'],r['view']]
            r['ratio']=r['shift']/r['scale']
            if arm=='mean_none':
                assert r['ratio']==float(target[key]['baseline_shift_ratio'])
        all_arms[arm]=raw
    if baseline_only:
        print('Verified all 240 stored baseline ratios against the independent teacher report.')
        return
    out=HERE/('endpoint_CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    paired=[]
    for control,candidate in combinations(arms,2):
        for key,t in target.items():
            a,b=all_arms[control][key],all_arms[candidate][key]
            paired.append(dict(control=control,candidate=candidate,case=t['case'],task=t['task'],category=t['category'],view=t['view'],
                target_ratio=float(t['target_shift_ratio']),control_ratio=a['ratio'],candidate_ratio=b['ratio'],
                ratio_delta=b['ratio']-a['ratio'],absolute_shift_delta=b['shift']-a['shift'],
                clean_separation_delta=b['scale']-a['scale'],control_success=int(a['ood_success']),candidate_success=int(b['ood_success'])))
    summary=[]
    for control,candidate in combinations(arms,2):
        for category in ('Light Conditions','Background Textures','Sensor Noise'):
            for view in ('external','wrist'):
                g=[r for r in paired if (r['control'],r['candidate'],r['category'],r['view'])==(control,candidate,category,view)]
                assert len(g)==40 and len({r['task'] for r in g})==10
                gains=[r for r in g if r['candidate_success']>r['control_success']]
                losses=[r for r in g if r['candidate_success']<r['control_success']]
                summary.append(dict(control=control,candidate=candidate,category=category,view=view,n=len(g),
                    control_median=median(r['control_ratio'] for r in g),candidate_median=median(r['candidate_ratio'] for r in g),
                    paired_ratio_change=median(r['ratio_delta'] for r in g),
                    paired_absolute_shift_change=median(r['absolute_shift_delta'] for r in g),
                    paired_clean_separation_change=median(r['clean_separation_delta'] for r in g),
                    ratio_reduced=sum(r['ratio_delta']<0 for r in g),ratio_equal=sum(r['ratio_delta']==0 for r in g),
                    gained=len(gains),drift_reduced_on_gains=sum(r['ratio_delta']<0 for r in gains),
                    lost=len(losses),drift_reduced_on_losses=sum(r['ratio_delta']<0 for r in losses)))
    write(out/'pairs.csv',paired)
    write(out/'summary.csv',summary)
    (out/'completed.json').write_text(json.dumps(dict(sources=proofs,protocol_sha256=sha(HERE/'endpoint_plan.json'),
        identical_observation_archives=140,paired_rows=len(paired),new_rollouts=0,policy_updates=0),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-baseline',action='store_true')
    main(parser.parse_args().check_baseline)
