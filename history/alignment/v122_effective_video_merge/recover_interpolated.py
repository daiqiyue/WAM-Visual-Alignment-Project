"""Resume the v121 dispatcher after a proved zero-action renderer failure."""

import fcntl
import os
import time

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v121_adapter_interpolation import evaluation as v121


NODES = ('compute-node','compute-node','compute-node')


def prepare_retry():
    with (v121.EVAL/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = v121.EVAL/'dispatch.json'
        report = v121.read(path)
        m,protocol = v121.checked()
        active = [r for r in report['records'] if not v121.proof_path(r['shard']).is_file()]
        assert len(active)<=1
        if not active:
            return 'resume'
        record = active[0]
        job, shard = record['job'], record['shard']
        if observe(job)!=('FAILED','1:0'):
            return 'resume'
        directory = v121.EVAL/f'shard{shard}/GPU_{job}'
        status = directory/'status.json'
        s = v121.read(status)
        assert s['job']==job and s['manifest_sha256']==m['identity_sha256']
        assert s['status']=='infrastructure_error' and s['phase']=='renderer_preflight'
        assert not s['results'] and 'Canonical renderer reset mismatch' in s['error']
        assert s['no_outcome_imputed'] and 'inference' not in s and 'IPC' not in s
        reset = v121.read(directory/'reset/progress.json')
        assert reset['policy_actions']==0 and not reset['rows'][-1]['passed']
        cases = v121.cases_for_shard(protocol,shard)
        assert all(not (v121.OUTPUT/'rollouts'/c['suite']/c['case_id']).exists() for c in cases)
        history = report.setdefault('preserved_zero_action_attempts',[])
        base = {s['node']} | {r['node'] for r in history if r['shard']==shard}
        choices = [node for node in NODES if node not in base]
        if not choices:
            return 'no_other_validated_node'
        node = choices[0]
        replacement = submit(['--nodelist='+node,str(v121.BASE/'EVALUATE_GPU.sbatch'),str(shard)])
        if not replacement:
            return 'waiting_for_submission_slot'
        history.append(dict(record,node=s['node'],status_sha256=sha(status),policy_actions=0,
                            replace_node=node,replacement_GPU_job=replacement))
        report['records'][report['records'].index(record)] = dict(shard=shard,job=replacement)
        report.update(utc=now(),state='retry_submitted_same_recipe_cases',recovery_CPU_job=os.environ['SLURM_JOB_ID'])
        write(path,report)
        return 'resume'


def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    end = time.monotonic()+51_000
    while time.monotonic()<end:
        status = prepare_retry()
        print(status,flush=True)
        if status=='resume':
            v121.dispatch()
            report = v121.read(v121.EVAL/'dispatch.json')
            if report['state']!='terminal_shard_preserved_for_inspection':
                return
        elif status=='no_other_validated_node':
            return
        time.sleep(25)


if __name__ == '__main__':
    run()
