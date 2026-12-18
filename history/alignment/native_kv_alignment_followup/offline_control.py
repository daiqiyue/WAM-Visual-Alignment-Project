"""Measure the fixed current-K/V target on the archived matched native endpoint."""

import os
from unittest.mock import patch

from .common import BASE, ROOT, checked, read, sha, write


def main():
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from v33 import common
    allocation=live_allocation()
    with patch.object(common,'allocation',live_allocation):
        import torch
        from v67_arps.utils import fingerprint
        from v92_checkpoint_io.checkpoint import load
        from .training import restore,validation
        from .update import CurrentTeacher
        p=checked()
        torch.set_num_threads(8)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        job=os.environ['SLURM_JOB_ID']
        out=BASE/'offline_control'/('GPU_'+job)
        out.mkdir(parents=True)
        runtime,opt=restore(out/'runtime',p)
        point=p['matched_native_endpoint']
        original_plan=ROOT/'alignment/v216_contact_direct/production/plan.json'
        assert load(point['receipt'],runtime,read(original_plan))['step']==15000
        assert fingerprint(runtime.model)==point['fingerprint']
        teacher=CurrentTeacher()
        before=fingerprint(runtime.model)
        scores=validation(runtime,teacher,p)
        assert len(scores['windows'])==142 and scores['episodes']==71
        assert scores['auxiliary_windows']==20
        assert fingerprint(runtime.model)==before and runtime.teacher is None
        assert all(v.grad is None for v in runtime.model.parameters())
        result=dict(job=job,plan=p['identity_sha256'],node=allocation['NodeList'],
                    checkpoint_sha256=point['receipt']['sha256'],checkpoint_step=15000,
                    original_checkpoint_plan_sha256=sha(original_plan),scores=scores,
                    weights_unchanged=True,optimizer_updates=0,new_rollouts=0,teacher_cost=teacher.cost(),
                    source='Existing matched native15k checkpoint, fixed clean validation only')
        write(out/'completed.json',result)
        write(BASE/'offline_control_completed.json',dict(job=job,path=str(out/'completed.json'),
              sha256=sha(out/'completed.json')))
        print('ARCHIVED_MATCHED_NATIVE_CURRENT_KV_MEASURED',scores['auxiliary'],flush=True)


if __name__=='__main__':
    main()
