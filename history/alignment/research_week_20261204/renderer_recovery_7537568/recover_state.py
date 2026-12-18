"""Preserve one zero-rollout renderer failure and release its abandoned reservation."""
import fcntl
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2]
study = root/'alignment/teacher_mean_alignment'
dev = study/'evaluations/mean_none/development'
assets = Path('/path/to/shared/assets/cosmos_visual_alignment/teacher_mean_alignment/evaluation/mean_none')
case = 'plus_t00_c0_v0_i07'
old = assets/'rollouts/plus'/case
archive = assets/'infrastructure_attempts/GPU_7537568'/case
evidence = here/'before'
evidence.mkdir(exist_ok=True)
def read(p):
    return json.loads(p.read_bytes())
def write(p, value):
    temp = p.with_suffix('.recovery.tmp')
    with temp.open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')
    temp.replace(p)
def preserve(p, name):
    dest = evidence/name
    if dest.exists():
        assert dest.read_bytes() == p.read_bytes()
    else:
        shutil.copy2(p,dest)
def filesums(d):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()}

account = subprocess.check_output(['sacct','-X','-n','-P','-j','7537568,7296336','-o','JobIDRaw,State,ExitCode,ElapsedRaw'],text=True)
assert all(j+'|FAILED|1:0|' in account for j in ('7537568','7296336'))
(evidence/'accounting.txt').write_text(account)
with (dev/'dispatch.lock').open('a') as dl, (dev/'budget.lock').open('a') as bl:
    for lock in (dl,bl):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    d=read(dev/'dispatch.json')
    b=read(dev/'budget.json')
    assert d['jobs']=={'0':'7536637','1':'7537568'} and d['eval_terminal']==['FAILED','1:0']
    assert set(b['active'])=={case} and b['active'][case]['job']=='7537568' and b['active'][case]['unresolved_exception']
    assert len(b['history'])==20 and all(x['job']=='7536637' for x in b['history'])
    assert not (dev/'evaluation_claims/mean_none/shard1').exists()
    status=dev/'shard1/GPU_7537568/status.json'
    fail=read(status)
    assert fail['results']==[] and fail['no_outcome_imputed'] and 'MagickWand shared library not found' in fail['error']
    assert list(dev.glob('verified_shard*.json'))==[dev/'verified_shard0.json']
    for path in (dev/'dispatch.json',dev/'budget.json',dev/'plan.json',dev/'verified_shard0.json',status,study/'eval-7537568.log',study/'dev-dispatch-7296336.log',study/'EVAL_GPU.sbatch'):
        preserve(path,path.name)
    assert old.is_dir() and not archive.exists() and list(old.parent.iterdir())==[old]
    hashes=filesums(old)
    assert set(hashes)=={'reset.json','trial_contract.json'}
    contract=read(old/'trial_contract.json')
    assert contract['GPU_job']=='7537568' and contract['case_id']==case and contract['eval_plan_sha256']==read(dev/'plan.json')['identity_sha256']
    for name in hashes:
        preserve(old/name,name)
    archive.parent.mkdir(parents=True,exist_ok=True)
    old.rename(archive)
    assert filesums(archive)==hashes
    b['active'].pop(case)
    d['jobs'].pop('1')
    d.pop('eval_terminal')
    d['status']='zero_rollout_renderer_failure_archived'
    write(dev/'budget.json',b)
    write(dev/'dispatch.json',d)
    write(here/'handoff.json',dict(failed_GPU='7537568',failed_controller='7296336',archive=str(archive),files_sha256=hashes,
        new_results=0,retained_clean_job='7536637',failed_accounting=account,prior_state=str(evidence)))
