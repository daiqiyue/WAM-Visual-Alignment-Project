"""Recover only proved zero-action renderer failures of an effective merge shard."""

import fcntl
import os
import time

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v121_adapter_interpolation.evaluation import cases_for_shard

from . import direct as target
from .recover_interpolated import NODES


def prepare():
    path=target.EVAL/'dispatch.json'
    with (target.EVAL/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        d=target.read(path)
        manifest,protocol=target.checked()
        pending=[r for r in d['jobs'] if not (target.EVAL/f"verified_shard{r['shard']}.json").is_file()]
        assert len(pending)<=1
        if not pending:
            return 'resume'
        failed=pending[0]
        job,shard=failed['job'],failed['shard']
        if observe(job)!=('FAILED','1:0'):
            return 'resume'
        out=target.EVAL/f'shard{shard}/GPU_{job}'
        status=out/'status.json'
        s=target.read(status)
        assert s['job']==job and s['manifest_sha256']==manifest['identity_sha256']
        assert s['status']=='infrastructure_error' and s['phase']=='renderer'
        assert s['no_outcome_imputed'] and not s['results'] and 'deployment' not in s and 'IPC' not in s
        assert 'Canonical renderer reset mismatch' in s['error']
        reset=target.read(out/'reset/progress.json')
        assert reset['policy_actions']==0 and not reset['rows'][-1]['passed']
        assert all(not target.trial_dir(c).exists() for c in cases_for_shard(protocol,shard))
        past=d.setdefault('preserved_zero_action_attempts',[])
        nodes={s['node']}|{r['node'] for r in past if r['shard']==shard}
        choices=[n for n in NODES if n not in nodes]
        if not choices:
            return 'renderer_nodes_exhausted'
        node=choices[0]
        retry=submit(['--nodelist='+node,str(target.BASE/'EVALUATE_GPU.sbatch'),str(shard)])
        if not retry:
            return 'waiting_for_slurm_submit_slot'
        past.append(dict(failed,node=s['node'],zero_policy_actions=True,status_sha256=sha(status),replacement=retry))
        d['jobs'][d['jobs'].index(failed)]=dict(shard=shard,job=retry,node=node)
        d.update(utc=now(),state='same_shard_retried_after_zero_actions',recovery_CPU=os.environ['SLURM_JOB_ID'])
        write(path,d)
        return 'resume'


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    end=time.monotonic()+51_000
    while time.monotonic()<end:
        mode=prepare()
        print(mode,flush=True)
        if mode=='resume':
            target.dispatch()
            if target.read(target.EVAL/'dispatch.json')['state']!='terminal_shard_preserved_for_inspection':
                return
        elif mode=='renderer_nodes_exhausted':
            return
        time.sleep(25)


if __name__=='__main__':
    main()
