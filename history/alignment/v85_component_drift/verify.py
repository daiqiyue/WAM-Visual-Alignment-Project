"""Paired CPU summary, preserving all window losses and interaction terms."""
import json,csv
from pathlib import Path
from v33.common import ROOT,write,sha,now
BASE=ROOT/'alignment/v85_component_drift'

def main():
    p=json.loads((BASE/'plan.json').read_text());r=json.loads((BASE/'GPU_completed.json').read_text());out=Path(r['results'])
    assert sha(out/'completed.json')==r['source_sha256'];d=json.loads((out/'completed.json').read_text())
    assert d['optimizer_updates']==d['new_rollouts']==0 and d['plan_sha256']==p['identity_sha256']
    conditions={r['condition']:r for r in d['conditions']};assert set(conditions)==set(p['conditions'])
    assert conditions['initial_all']['original_endpoint_all_samples_exact'] and conditions['trained_all']['original_endpoint_all_samples_exact']
    rows=[];summary={}
    for split in ['train','validation']:
        means={k:v[split]['mean_action_FM_loss'] for k,v in conditions.items()}
        summary[split]=dict(losses=means,head_only_change=means['trained_head_only']-means['initial_all'],
              nonhead_only_change=means['trained_nonhead_only']-means['initial_all'],
              combined_change=means['trained_all']-means['initial_all'],
              nonlinear_interaction=means['trained_all']-means['trained_head_only']-means['trained_nonhead_only']+means['initial_all'])
        for name,c in conditions.items():
            for sample in c[split]['samples']:rows.append(dict(condition=name,split=split,**sample))
    with (out/'window_losses.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    proof=dict(status='completed_GPU_CPU_verified',utc=now(),GPU_job=d['GPU_job'],plan_sha256=p['identity_sha256'],
          source_sha256=r['source_sha256'],summary=summary,rows=len(rows),optimizer_updates=0,new_rollouts=0,
          exact_original_endpoint_windows=80,results=str(out))
    write(out/'CPU_verified.json',proof);write(BASE/'completed.json',proof);print(json.dumps(proof),flush=True)

if __name__=='__main__':main()
