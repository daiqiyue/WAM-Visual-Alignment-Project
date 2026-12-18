import argparse
import subprocess
import sys
from .common import gate


def main():
    p=argparse.ArgumentParser();p.add_argument('--setting',choices=['uniform_memory','velocity_memory'],required=True)
    p.add_argument('--check-only',action='store_true');a=p.parse_args();plan=gate()
    tasks=sorted(c['task_index'] for c in plan['cases'] if c['setting']==a.setting);assert tasks
    if a.check_only:print(dict(source_and_impact_gate_passed=True,setting=a.setting,tasks=tasks));return
    for task in tasks:
        subprocess.run([sys.executable,'-u','-m','v24.semantic_visibility_fix3.correction1.worker',
                        '--setting',a.setting,'--task-index',str(task)],check=True)


if __name__=='__main__':main()
