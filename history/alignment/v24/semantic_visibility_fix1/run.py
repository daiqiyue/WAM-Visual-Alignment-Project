"""Fresh replay workers; audit grouping reuses the two already-qualified probes."""
import argparse
import os
import subprocess
import sys
from .common import HERE,gate,read,write_new


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['qualification','audit'],required=True)
    p.add_argument('--shard',type=int,choices=range(4),default=0);p.add_argument('--check-only',action='store_true');a=p.parse_args()
    plan=gate()
    if a.stage=='audit':assert read(HERE/'evidence/qualification.json')['passed']
    if a.check_only:print(dict(source_and_CPU_fixture_admitted=True,stage=a.stage,shard=a.shard));return
    assert os.environ.get('SLURM_JOB_ID')
    if a.stage=='qualification':work=[('uniform_memory',2,'native_base'),('uniform_memory',2,'probe'),('uniform_memory',0,'probe')]
    else:work=[(c['setting'],c['task_index'],'probe') for i,c in enumerate(plan['cases']) if i%4==a.shard]
    done=[]
    for setting,task,name in work:
        path=HERE/'outputs'/setting/f'task{task:02d}'/name/'result.json'
        if path.exists():
            assert a.stage=='audit' and (setting,task,name) in [('uniform_memory',2,'probe'),('uniform_memory',0,'probe')]
            old=read(path);assert old['state']=='completed_saved_command_semantic_replay' and old['plan_sha256']==plan['identity_sha256']
        else:
            subprocess.run([sys.executable,'-u','-m','v24.semantic_visibility_fix1.replay',
                            '--setting',setting,'--task',str(task),'--pass-name',name],check=True)
        done.append(dict(setting=setting,task_index=task,pass_name=name))
    write_new(HERE/'outputs'/f'{a.stage}_{a.shard}_completed.json',dict(passed=True,GPU_job=os.environ['SLURM_JOB_ID'],
              plan_sha256=plan['identity_sha256'],completed=done,policy_calls=0,new_policy_rollouts=0))


if __name__=='__main__':main()
