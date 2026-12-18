"""Establish whether the existing native 5k rollouts have the same actual weights."""
import os
from pathlib import Path

import torch

from v33.common import now, sha, write
from v100_native_relation_evaluation.common import BASE as PRIOR, checked_plan as prior_protocol
from v100_native_relation_evaluation.inference import pinned_model
from v110_key_selected_evaluation.common import checked_plan as current_protocol
from v114_dino_spatial_relation.audit_adapter_drift import parameters, read

from .screen import BASE, checked


def main():
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    proposed = checked()['endpoints']['native']['checkpoint']
    _, old = pinned_model('none')
    x,cx = parameters(proposed,5000)
    y,cy = parameters(old['receipt'],5000)
    assert set(x)==set(y) and cx['split']==cy['split']=='train'
    matches = {name:torch.equal(x[name],y[name]) for name in x}
    _, previous = prior_protocol()
    _, reference = current_protocol()
    assert previous['cases']==reference['cases']
    summary = PRIOR/'full_results/summary.json'
    receipt = read(PRIOR/'full_completed.json')
    assert receipt['sha256']==sha(summary) and read(summary)['valid_rollouts']==420
    plan = BASE/'plan.json'
    report = dict(utc=now(),status='verified_reference_checkpoint_comparison',CPU_job=os.environ['SLURM_JOB_ID'],
                  CPU_step=os.environ.get('SLURM_STEP_ID'),plan_sha256=sha(plan),tensor_count=len(matches),
                  tensors_exact=sum(matches.values()),non_exact_tensors=[name for name,same in matches.items() if not same],
                  both_cover_same_clean_windows=set(cx['windows'])==set(cy['windows']),
                  exact_case_list=True,old_protocol_sha256=previous['identity_sha256'],
                  native_endpoint=proposed['sha256'],old_5k=old['sha256'],old_eval_summary_sha256=sha(summary),
                  old_csv_sha256=sha(PRIOR/'full_results/rollouts.csv'),pre_scoring_action_parity_still_required=True,
                  new_rollouts=0,scope='Weights and case list only. Actual action parity on frozen H100 is checked before reuse.')
    output=BASE/'native_reference_equivalence.json'
    assert not output.exists()
    write(output,report)
    print(len(matches),sum(matches.values()),flush=True)


if __name__=='__main__':
    main()
