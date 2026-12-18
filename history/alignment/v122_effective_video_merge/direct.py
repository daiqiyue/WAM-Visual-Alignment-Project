"""Direct paired clean/Plus rollouts for the one locked effective-video recipe."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import os
from pathlib import Path
import time

from v33.common import SHARED, digest, now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired, read
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v117_wrist_spatial import production as uniform
from v119_wrist_change import production as weighted
from v119_wrist_change.paired_evaluation import ARMS, STEPS, asset_arm
from v121_adapter_interpolation import evaluation as prior


BASE = Path(__file__).resolve().parent
EVAL = BASE/'evaluation'
OUTPUT = SHARED/'assets/cosmos_visual_alignment/v122_effective_video_merge'
MANIFEST = EVAL/'manifest.json'
ARM = 'effective_video_rank8'
FAMILY = 'v122_clean_selected_original_rank_video_merge'


def capacity():
    with storage_snapshot_lock():
        base = uniform.reserve(uniform.checked_plan())
        p = weighted.checked_plan()
        fit = max(0, p['reserve_bytes']-used_bytes(weighted.ASSETS))
        existing_eval = sum(max(0, prior.ARM_LIMIT-used_bytes(asset_arm(step,arm))) for step in STEPS for arm in ARMS)
        remaining = {name:max(0, prior.ARM_LIMIT-used_bytes(path)) for name,path in
                     (('v121',prior.OUTPUT),('v122',OUTPUT))}
        total = base['used_bytes']+base['anticipated_bytes']+fit+existing_eval+sum(remaining.values())
        result = dict(utc=now(),base=base,weighted_fit_remaining_bytes=fit,weighted_eval_remaining_bytes=existing_eval,
                      merge_eval_remaining_bytes=remaining,projected_bytes=total,limit_bytes=prior.CAP,passed=total<=prior.CAP)
        write(EVAL/'capacity.json',result)
        return result


def admit():
    job = read(BASE/'submission.json')['GPU_job']
    if observe(job) != ('COMPLETED','0:0'):
        return 'screen_not_successfully_completed'
    screen = BASE/f'GPU_{job}'/'completed.json'
    raw, p = read(screen), read(BASE/'plan.json')
    assert raw['plan_sha256'] == p['identity_sha256'] and raw['new_optimizer_updates'] == 0
    assert raw['points'][0]['variant']=='native' and raw['points'][0]['reproduced_native']
    ceiling = raw['points'][0]['mean_action_FM']*p['max_relative_clean_FM']
    qualified = [r for r in raw['points'] if r['variant']==ARM and r['mean_action_FM']<=ceiling]
    if not qualified:
        assert raw['selected_alpha'] is None
        return 'no_clean_qualified_candidate'
    picked = max(qualified,key=lambda r:r['alpha'])
    assert picked['alpha']==raw['selected_alpha'] and len(picked['rows'])==p['samples']
    origin, protocol = prior.checked()
    room = capacity()
    if not room['passed']:
        return 'insufficient_shared_storage'
    recipe = dict(alpha=picked['alpha'], factors_sha256=picked['trainable_tensor_sha256'], screen_sha256=sha(screen),
                  plan_sha256=sha(BASE/'plan.json'), endpoints=p['endpoints'])
    m = dict(family=FAMILY,recipe=recipe,recipe_sha256=digest(recipe),fixtures=origin['fixtures'],
             prior_eval_manifest_sha256=sha(prior.MANIFEST),protocol_sha256=protocol['identity_sha256'],
             cases=origin['case_ids'],capacity=room,historical_control_sha256=origin['historical_native_sha256'],
             sources={n:sha(BASE/n) for n in ('direct.py','evaluate_gpu.py','EVALUATE_GPU.sbatch')})
    m['identity_sha256']=digest(m)
    assert not MANIFEST.exists()
    write(MANIFEST,m)
    return 'admitted'


def checked():
    m = read(MANIFEST)
    assert m['identity_sha256']==digest({k:v for k,v in m.items() if k!='identity_sha256'})
    assert m['recipe_sha256']==digest(m['recipe']) and m['family']==FAMILY and m['capacity']['passed']
    assert sha(prior.MANIFEST)==m['prior_eval_manifest_sha256'] and sha(BASE/'plan.json')==m['recipe']['plan_sha256']
    assert all(sha(BASE/n)==h for n,h in m['sources'].items())
    old, protocol = prior.checked()
    assert old['fixtures']==m['fixtures'] and old['historical_native_sha256']==m['historical_control_sha256']
    assert m['cases']==[r['case_id'] for r in protocol['cases']] and m['protocol_sha256']==protocol['identity_sha256']
    return m, protocol


def trial_dir(case):
    return OUTPUT/'rollouts'/case['suite']/case['case_id']


def audit(shard, job):
    m, protocol = checked()
    status_path = EVAL/f'shard{shard}/GPU_{job}/status.json'
    s = read(status_path)
    assert s['status']=='completed' and s['manifest_sha256']==m['identity_sha256'] and s['job']==job
    assert s['renderer']['all_four_exact'] and s['renderer']['policy_actions']==0
    assert s['IPC']['bitwise_equal_physical_actions']
    assert s['deployment']['factors_sha256']==m['recipe']['factors_sha256']
    assert s['deployment']['actual_readers']==32 and s['deployment']['teacher_absent']
    assert len(s['deployment']['native_replay'])==4 and all(s['deployment']['native_replay'].values())
    model = dict(arm=ARM,step=5000,sha256=m['recipe_sha256'])
    control = dict(arm='none',step=5000,sha256=m['historical_control_sha256'])
    old_proof = read(prior.BASE/'native_reference_equivalence.json')
    old_rows = prior.historical_rows(old_proof)
    cases = prior.cases_for_shard(protocol,shard)
    assert [r['case_id'] for r in s['results']]==[c['case_id'] for c in cases]
    rows = []
    for case, saved in zip(cases,s['results'],strict=True):
        folder = trial_dir(case)
        row = check_trial(folder,case,model,protocol['identity_sha256'],require_v94_observer=False)
        assert row['success']==saved['success'] and row['steps']==saved['steps']
        meta = read(folder/'metadata.json')
        assert meta['factors_sha256']==m['recipe']['factors_sha256'] and meta['manifest_sha256']==m['identity_sha256']
        old = old_rows[case['case_id']]
        reference = check_trial(Path(old['metadata']).parent,case,control,old_proof['old_protocol_sha256'],
                                require_v94_observer=False)
        assert all(str(reference[k])==old[k] for k in ('success','steps','metadata_sha256','executed_action_array_sha256'))
        rows.extend((dict(row,source=FAMILY),dict(reference,source='replayed_native5k_reference')))
    assert len(rows)==40
    write(EVAL/f'verified_shard{shard}.json',dict(utc=now(),job=job,manifest_sha256=m['identity_sha256'],
          status_sha256=sha(status_path),rows=rows))


def summarize():
    m,_ = checked()
    proofs = [read(EVAL/f'verified_shard{i}.json') for i in range(7)]
    assert all(p['manifest_sha256']==m['identity_sha256'] for p in proofs)
    rows = [row for proof in proofs for row in proof['rows']]
    assert len(rows)==len({(r['arm'],r['case_id']) for r in rows})==280
    metrics = {}
    for category in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        block = [r for r in rows if r['category']==category or (category=='OOD' and r['suite']=='plus')]
        metrics[category] = dict(**paired(block,'none',ARM),
            successes=Counter(r['arm'] for r in block if r['success']),
            task_cluster_95pp=cluster_interval(block,'none',ARM))
    write(EVAL/'summary.json',dict(utc=now(),status='verified_fixed_exposed_development',
          manifest_sha256=m['identity_sha256'],metrics=metrics,rows=rows))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    EVAL.mkdir(exist_ok=True)
    path = EVAL/'dispatch.json'
    with (EVAL/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        d = read(path) if path.is_file() else dict(jobs=[])

        def update(state):
            d.update(utc=now(),state=state,CPU_job=os.environ['SLURM_JOB_ID'],CPU_step=os.environ.get('SLURM_STEP_ID'))
            write(path,d)

        if not MANIFEST.is_file():
            update('verifying_screen_and_reservations')
            status = admit()
            update(status)
            if status != 'admitted':
                return
        stop = time.monotonic()+51_000
        while time.monotonic()<stop:
            pending = [i for i in range(7) if not (EVAL/f'verified_shard{i}.json').is_file()]
            if not pending:
                summarize()
                update('all_140_trials_verified')
                return
            shard = pending[0]
            current = next((j for j in d['jobs'] if j['shard']==shard),None)
            if current:
                state, code = observe(current['job'])
                current.update(slurm_state=state,exit_code=code)
                if (state,code)==('COMPLETED','0:0'):
                    audit(shard,current['job'])
                    update('shard_verified')
                    continue
                if state not in prior.LIVE:
                    update('terminal_shard_preserved_for_inspection')
                    return
                update('watching_fixed_shard')
            else:
                node = prior.NODES[shard % len(prior.NODES)]
                timing = ['--time-min=00:35:00'] if shard==0 else []
                job = submit([*timing,'--nodelist='+node,str(BASE/'EVALUATE_GPU.sbatch'),str(shard)])
                if job:
                    d['jobs'].append(dict(shard=shard,job=job,node=node))
                    update('shard_submitted')
                else:
                    update('slurm_submit_slots_exhausted')
            time.sleep(25)
        update('allocation_ending_preserved_all_receipts')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.parse_args()
    dispatch()
