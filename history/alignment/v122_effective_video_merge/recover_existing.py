"""Continue the pending v110/v113 cases after proved zero-action renderer failures."""

from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import time

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v110_key_selected_evaluation import recover_dispatch as native
from v110_key_selected_evaluation.dispatch_ood import observe, submit


BASE = Path(__file__).resolve().parent
NODES = ('compute-node', 'compute-node', 'compute-node')


def patch_recovery(arm, shard, protocol, job):
    from v113_grouped_patch_alignment.evaluate_pair import BASE as PATCH, EVAL, OUTPUT
    shard_dir = EVAL/arm/f'shard{shard}'
    status_path = shard_dir/'status.json'
    cases = protocol['cases'][20*shard:20*(shard+1)]
    ledger = read(EVAL/'budget.json')
    ids = {arm+'_'+case['case_id'] for case in cases}
    assert not ids.intersection(ledger['active']) and not ids.intersection(r['key'] for r in ledger['history'])
    assert all(not (OUTPUT/'rollouts'/arm/case['suite']/case['case_id']).exists() for case in cases)
    source = OUTPUT/'preflight'/arm/f'shard{shard}'
    archive = EVAL/'infrastructure_attempts'/f'renderer_GPU_{job}'
    if not status_path.exists():
        # Earlier recovery preserved the status file separately, leaving an
        # empty local directory that the original evaluator refuses to reuse.
        index = 2*shard+('control','grouped_patch').index(arm)
        log = PATCH/f'PAIR-EVAL-{job}_{index}.log'
        assert f"FileExistsError: [Errno 17] File exists: '{shard_dir}'" in log.read_text()
        assert shard_dir.is_dir() and not any(shard_dir.iterdir()) and not source.exists()
        archive.mkdir(parents=True)
        shard_dir.rename(archive/'empty_local_shard')
        return dict(log=str(log),log_sha256=sha(log),archived_local_directory=str(archive/'empty_local_shard'),
                    reason='stale_local_directory',valid_trials=0,policy_actions=0)
    state = read(status_path)
    assert state['GPU_job']==job and state['status']=='infrastructure_error' and not state['results']
    assert 'Canonical renderer reset mismatch' in state['error']
    assert not any(k in state for k in ('renderer_probe','inference_contract','IPC'))
    reset = read(source/'reset/progress.json')
    assert reset['policy_actions']==0 and not reset['rows'][-1]['passed']
    before, renderer = sha(status_path), sha(source/'reset/progress.json')
    stored = OUTPUT/'preflight_history'/arm/f'GPU_{job}'
    stored.parent.mkdir(parents=True,exist_ok=True)
    assert not stored.exists() and not archive.exists()
    source.rename(stored)
    archive.parent.mkdir(parents=True,exist_ok=True)
    shard_dir.rename(archive)
    preserved = archive/'status.json'
    assert sha(preserved)==before and sha(stored/'reset/progress.json')==renderer
    return dict(status=str(preserved),status_sha256=before,renderer=str(stored),renderer_sha256=renderer,
                valid_trials=0,policy_actions=0)


def run(kind):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    target = BASE/f'{kind}_recovery.json'
    if kind=='native':
        plan,protocol = native.checked_plan()
        previous = native.BASE/'ood_recovery_progress.json'
        arms,max_live = native.ARMS,plan['max_active_trials']
        script = native.BASE/'evaluate.sbatch'
        lock_path = native.BASE/'ood_dispatch.lock'
        get_index = lambda arm, shard: arms.index(arm)*6+shard-1
        proof = lambda arm, shard, job: native.completed_proof(arm,shard,protocol,job)
        archive = native.preserve_renderer_failure
        arguments = ['plus']
        time_limit = '02:00:00'
    else:
        from v113_grouped_patch_alignment.dispatch_remaining import BASE as PATCH, verify_shard
        from v113_grouped_patch_alignment.evaluate_pair import EVAL
        from v113_grouped_patch_alignment.evaluation_manifest import ARMS, checked_evaluation
        plan,protocol = checked_evaluation()
        previous = EVAL/'remaining_plus_dispatch.json'
        arms,max_live = ARMS,1
        script = PATCH/'PAIR_EVAL_GPU.sbatch'
        lock_path = EVAL/'remaining_plus.lock'
        get_index = lambda arm, shard: 2*shard+arms.index(arm)
        proof = lambda arm, shard, job: verify_shard(arm,shard,plan)
        archive = patch_recovery
        arguments = []
        time_limit = '03:30:00'

    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old = read(previous)
        parent = old.get('CPU_job',old.get('CPU_dispatch'))
        assert observe(parent)==('FAILED','1:0')
        if target.is_file():
            r = read(target)
            assert r['orig_sha256']==sha(previous)
        else:
            records = []
            for entry in old['records']:
                row = dict(entry)
                row['handle'] = entry.get('handle',entry.get('gpu_handle'))
                row.setdefault('node','compute-node')
                records.append(row)
            r = dict(kind=kind,orig_sha256=sha(previous),records=records)
        expected = [(arm,shard) for shard in range(1,7) for arm in arms]

        def commit(state):
            r.update(utc=now(),status=state,CPU_job=os.environ['SLURM_JOB_ID'])
            write(target,r)

        finish = time.monotonic()+51_000
        while time.monotonic()<finish:
            active = 0
            found = set()
            waiting = []
            for arm,shard in expected:
                history = [row for row in r['records'] if (row['arm'],row['shard'])==(arm,shard)]
                last = history[-1] if history else None
                if kind=='patch' and shard==1:
                    assert old['original_first_shard_proofs'][arm]==proof(arm,shard,None)
                    found.add((arm,shard))
                    continue
                if last and 'zero_action_failure' not in last:
                    state,code = observe(last['handle'])
                    last.update(slurm_state=state,exit_code=code)
                    job = last['handle'].split('_')[0]
                    if (state,code)==('COMPLETED','0:0'):
                        last['checked_status_sha256'] = proof(arm,shard,job)
                        found.add((arm,shard))
                        continue
                    if state in native.LIVE:
                        active += 1
                        continue
                    if (state,code)!=('FAILED','1:0'):
                        commit('terminal_shard_kept_for_review')
                        return
                    commit('checking_zero_rollout_renderer_failure')
                    last['zero_action_failure'] = archive(arm,shard,protocol,job)
                    commit('zero_rollout_failure_preserved')
                tried = {row['node'] for row in history if row.get('zero_action_failure',{}).get('reason')!='stale_local_directory'}
                choices = [n for n in NODES if n not in tried]
                if choices:
                    waiting.append((arm,shard,choices[0]))
            for arm,shard,node in waiting[:max(0,max_live-active)]:
                index = get_index(arm,shard)
                job = submit([f'--array={index}',f'--time={time_limit}',f'--nodelist={node}',str(script),*arguments])
                if job:
                    r['records'].append(dict(arm=arm,shard=shard,handle=f'{job}_{index}',node=node))
                    active += 1
                    commit('fixed_shard_submitted')
            if len(found)==len(expected):
                if kind=='native':
                    job = submit([str(native.BASE/'summary.sbatch'),'full'])
                    if not job:
                        time.sleep(25)
                        continue
                    r['CPU_summary']=job
                else:
                    import sys
                    from v113_grouped_patch_alignment.summary_pair import main as summarize
                    sys.argv=[sys.argv[0],'--scope','full']
                    summarize()
                commit('all_fixed_shards_finished')
                return
            r.update(completed_shards=len(found),active_shards=active)
            commit('observing_fixed_shards' if active or waiting else 'three_rendering_nodes_exhausted')
            if not active and not waiting:
                return
            time.sleep(25)
        commit('controller_ending_keep_gpu_jobs')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('kind',choices=('native','patch'))
    run(parser.parse_args().kind)
