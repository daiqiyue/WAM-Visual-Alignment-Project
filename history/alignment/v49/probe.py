"""Reuse the exact prior300-row sensitivity computation with an isolated teacher."""
import json
from .common import ROOT,BASE,ASSETS,plan,now,write
from .teacher import DenseTeacher

def main():
    identity=plan();proof=json.loads((BASE/'preflight_completed.json').read_text())
    assert proof['status']=='completed' and proof['plan_sha256']==identity['identity_sha256']
    import v43.probe as core
    import v6.teachers as legacy
    core.BASE=BASE;core.ASSETS=ASSETS;core.plan=plan
    created=[]
    def factory(kind):
        value=DenseTeacher(kind);created.append(value);return value
    legacy.PatchTeacher=factory
    import torch
    with torch.no_grad():core.main()
    assert json.loads((BASE/'repeat_probe.json').read_text())['passed']
    assert len(created)==1 and created[0].calls==351
    write(BASE/'teacher_forward_completed.json',dict(status='completed',actual_forward_calls=351,unique_image_calls=350,extra_first_image_repeat=1,new_policy_rollouts=0,new_training_updates=0))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'probe_failure.json',dict(status='failed_teacher_probe_not_policy',utc=now(),error=traceback.format_exc(),new_training=0,new_rollouts=0))
        raise
