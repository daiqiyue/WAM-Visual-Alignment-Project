"""Measure the current K/V on archived, paired policy inputs without changing actions."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import torch
from wrappers.models import CurrentObservation
from v3.evaluate import Policy
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load as load_checkpoint
from v97_temporal_correspondence.objective import native_fields
from v103_action_key_relation.capture import projections
from v124_future_noise_medoid.screen import checked as base_plan, restore
from v499_authorized_ice_evaluation.dispatch import live_allocation
from teacher_mean_alignment.objective import FrozenMeanReadout, READERS, KINDS
from teacher_mean_alignment.train import checked as training_plan
from research_week_20261204.first_action_sensitivity.analyze import (
    ALIGN, STUDY, STATE_FIELDS, csv_out, load, sha, trial,
)
from research_week_20261204.verified_development import verified


HERE = Path(__file__).resolve().parent


@contextmanager
def capture_start(head):
    first, counts = {}, defaultdict(int)
    handles = []
    def observe(key, output):
        assert output.ndim == 3 and output.shape[:2] == (1,784)
        if key in first:
            assert torch.equal(first[key],output), (key,counts[key])
        else:
            first[key] = output.detach().clone()
        counts[key] += 1
    try:
        for key,module in projections(head).items():
            if key[0] in READERS:
                handles.append(module.register_forward_hook(lambda m,a,y,k=key: observe(k,y)))
        yield first,counts
    finally:
        for handle in handles:
            handle.remove()


def rms(x):
    return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))


@torch.no_grad()
def run(arm):
    job = live_allocation()['JobId']
    assert torch.cuda.is_available() and 'H100' in torch.cuda.get_device_name()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    lock = load(HERE/'protocol.json')
    assert all(sha(p)==v for p,v in lock['sources'].items())
    manifest = load(HERE.parent/'research_manifest.json')['existing_fixed_experiment']
    protocol = load(ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json')
    specs = {c['case_id']:dict(c,protocol=protocol['identity_sha256']) for c in protocol['cases']}
    refs = {}
    records = verified(arm,manifest,list(specs),refs)
    assert list(records)==list(specs) and len(records)==140
    pointer = load(STUDY/f'{arm}_TRAINING_VERIFIED.json')
    assert sha(pointer['path']) == pointer['sha256']
    audit = load(pointer['path']); trained = audit['result']
    assert audit['full20000_schedule_exact'] and trained['step']==30000
    assert set(r['checkpoint_sha256'] for r in records.values())=={trained['checkpoint']['sha256']}
    out = HERE/(arm+'_GPU_'+job)
    out.mkdir()
    targeter = FrozenMeanReadout(load(STUDY/'calibration_plan.json')['readout'],'cuda')
    feats,starts,source_rows = {},{},[]
    with TemporaryDirectory() as temp:
        rt = restore(Path(temp)/'runtime',base_plan())
        state = load_checkpoint(trained['checkpoint'],rt,training_plan(arm))
        assert state['step']==30000 and len(state['parameters'])==336
        del state
        assert fingerprint(rt.model)==trained['fingerprint'] and rt.teacher is None and rt.video_offset==0
        # The checkpoint fingerprint selects parameters using their original trainable flags.
        # Inference already runs under torch.no_grad().
        rt.model.eval()
        policy = Policy(rt)
        for cid,row in records.items():
            starts[cid] = trial(row,specs[cid])
            path = Path(row['metadata']).parent
            with np.load(path/'first_current_before_guard.npz',allow_pickle=False) as data:
                obs = CurrentObservation(data['image'],data['wrist_image'],data['proprio'],str(data['instruction'].item()))
            for k,x in [('external',obs.image),('wrist',obs.wrist_image),('proprio',obs.proprio)]:
                assert hashlib.sha256(x.tobytes()).hexdigest()==starts[cid][k]
            assert obs.instruction==starts[cid]['instruction']
            trace_path = path/'action_trace.jsonl'
            with trace_path.open() as f:
                trace = json.loads(f.readline())
            reset = policy.reset()
            assert reset['RNG_seed']==trace['video_seed']==7 and policy.calls==0
            with capture_start(rt.model.action_model) as (captured,counts):
                action = policy.action(obs,7)
            assert action.shape==(8,7) and hashlib.sha256(action.tobytes()).hexdigest()==trace['action_sha256'],cid
            assert set(counts)=={(r,k) for r in READERS for k in KINDS} and set(counts.values())=={4}, dict(counts)
            # Same current slot, crop, K/V pooling and clean per-channel scaling as the training objective.
            means = torch.stack([torch.stack([native_fields(captured[r,k])[:,0].mean(-2) for k in KINDS],dim=-2)
                                 for r in READERS],dim=2)
            normalized = targeter.normalize_student(means,[row['task_index']])
            feats[cid] = normalized[0].cpu().numpy()
            source_rows.append(dict(case=cid,observation_sha256=sha(path/'first_current_before_guard.npz'),
                                    action_trace_sha256=sha(trace_path),first_action_sha256=trace['action_sha256']))
        assert fingerprint(rt.model)==trained['fingerprint']
    rows,scale = [],[]
    for t in range(10):
        clean = [k for k in feats if records[k]['task_index']==t and records[k]['suite']=='clean']
        assert len(clean)==2
        for v,view in enumerate(('external','wrist')):
            scale.append(dict(task=t,view=view,between_clean_starts_RMS=rms(feats[clean[0]][v]-feats[clean[1]][v])))
    for cid,s in starts.items():
        r = records[cid]
        if r['suite']=='clean':
            continue
        clean = f"clean_t{r['task_index']:02}_i{r['init_state_id']:02}"
        c = starts[clean]
        assert all(s[k]==c[k] for k in STATE_FIELDS)
        assert r['policy_seed']==records[clean]['policy_seed']
        for view_index,view in enumerate(('external','wrist')):
            change=feats[cid][view_index]-feats[clean][view_index]
            rows.append(dict(case=cid,clean=clean,task=r['task_index'],category=r['category'],view=view,
                             pixels_different=s[view]!=c[view],KV_RMS=rms(change),K_RMS=rms(change[:,0]),
                             V_RMS=rms(change[:,1]),clean_success=records[clean]['success'],ood_success=r['success']))
    assert len(rows)==240 and len(scale)==20
    summary=[]
    for cat in ('Light Conditions','Background Textures','Sensor Noise'):
        for view in ('external','wrist'):
            subset=[r for r in rows if r['category']==cat and r['view']==view]
            assert len(subset)==40
            drift=median(r['KV_RMS'] for r in subset)
            separation=median(r['between_clean_starts_RMS'] for r in scale if r['view']==view)
            summary.append(dict(category=cat,view=view,median_KV_drift=drift,median_separation=separation,
                                drift_over_clean_separation=drift/separation if separation>0 else None))
    for name,data in [('cases',rows),('clean_separation',scale),('summary',summary),('archived_inputs',source_rows)]:
        csv_out(out/f'{name}.csv',data)
    result=dict(job=job,arm=arm,protocol_sha256=sha(HERE/'protocol.json'),training_audit=pointer,proofs=refs,
                cases=140,exact_first_action_hashes=140,matched_physical_pairs=120,policy_updates=0,new_rollouts=0,
                output_sha256={p.name:sha(p) for p in out.glob('*.csv')})
    (out/'completed.json').write_text(json.dumps(result,indent=2))
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=('mean_none','mean_task','mean_teacher'))
    run(parser.parse_args().arm)
