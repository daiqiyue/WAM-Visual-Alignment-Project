"""Exercise real lease exclusion, cap refusal and failed-writer retention."""
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
from .budget import Budget,used_bytes

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]


def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def claimant(base,assets,ready,release):
    b=Budget(base,assets,limit=1_000_000,per_case=100_000,max_active=1)
    with b.trial('concurrent'):
        ready.set();assert release.wait(10)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p=json.loads((BASE/'execution_plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for name,h in p['sources'].items():assert sha(ROOT/name)==h,name
    protocol=json.loads((ROOT/p['protocol']).read_text())
    assert protocol['identity_sha256']==p['protocol_sha256']
    assert len(protocol['cases'])==140 and all(c['suite']=='clean' for c in protocol['cases'][:20])
    assert p['automatic_OOD_submission'] is False and p['selected_step']==5000
    checks=[]
    with tempfile.TemporaryDirectory(prefix='v94_lease_cpu_') as temp:
        root=Path(temp);assets=root/'assets';assets.mkdir()
        target=root/'unrelated_large_asset';target.write_bytes(bytes(1_000_000))
        (assets/'link').symlink_to(target)
        assert used_bytes(assets)<100_000
        b=Budget(root/'budget',assets,limit=1_000_000,per_case=100_000,max_active=1)
        context=multiprocessing.get_context('spawn');ready=context.Event();release=context.Event()
        process=context.Process(target=claimant,args=(b.base,assets,ready,release));process.start()
        assert ready.wait(10)
        try:
            try:b.acquire('other')
            except AssertionError:checks.append('actual_concurrent_second_writer_refused')
            else:raise AssertionError('Unbounded concurrent writer')
        finally:release.set();process.join(10)
        assert process.exitcode==0
        with b.trial('valid'):(assets/'video').write_bytes(bytes(4096))
        state=json.loads((b.base/'budget.json').read_text());assert not state['active'] and len(state['history'])==2
        try:
            with b.trial('interrupted'):raise RuntimeError('Synthetic renderer interruption')
        except RuntimeError:pass
        state=json.loads((b.base/'budget.json').read_text());assert state['active']['interrupted']['unresolved_exception']
        try:b.acquire('interrupted')
        except AssertionError:checks.append('unresolved_failed_writer_never_reclaimed')
        else:raise AssertionError('Failed writer silently reclaimed')
        tiny=Budget(root/'tiny',assets,limit=100,per_case=100,max_active=4)
        try:tiny.acquire('over_cap')
        except AssertionError:checks.append('actual_asset_bytes_over_cap_refused')
        else:raise AssertionError('Asset cap ignored')
        checks.append('asset_symlink_target_not_double_counted')
    out=dict(status='completed_execution_CPU_checks',CPU_job=os.environ.get('SLURM_JOB_ID'),
        execution_plan_sha256=p['identity_sha256'],protocol_sha256=protocol['identity_sha256'],checks=checks,
        actual_GPU_restore='not run',renderer='not run',IPC='not run',new_rollouts=0,new_updates=0)
    assert not (BASE/'execution_CPU_verified.json').exists()
    (BASE/'execution_CPU_verified.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)


if __name__=='__main__':main()
