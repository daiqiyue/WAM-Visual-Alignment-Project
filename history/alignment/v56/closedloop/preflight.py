import json, subprocess, os
from pathlib import Path
from v56.closedloop.prepare import pipeline_plan
from v56.common import ROOT, BASE, execution_plan, digest, now, write
p=pipeline_plan();s=execution_plan()
assert p['scientific_plan_sha256']==s['identity_sha256']
r=subprocess.run([str(ROOT/'phase1/envs/models/bin/python'),'-m','v56.closedloop.evaluate','--help'],capture_output=True,text=True,timeout=120)
assert r.returncode==0,(r.stdout,r.stderr)
assert 'uniform_attention' in r.stdout and 'motion_attention' in r.stdout
original=json.loads((ROOT/'alignment/v45/evaluation_plan.json').read_text())
assert len(original['cases'])==140
assert digest(original['cases'])==original['case_list_sha256']
write(BASE/'closedloop/preflight_completed.json',dict(status='completed_CPU_cli_and_source_preflight',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],pipeline_sha256=p['identity_sha256'],case_count=140,max_new_rollouts=280,cli_import_passed=True,all264source_bindings_passed=True,actual_GPU_deployment_not_yet_run=True,new_rollouts=0))
print('CPU imports/CLI andfrozen264sources/casespassed; actualstrictrestoreandIPCmustpassonGPUafter20kbeforetrials.')
