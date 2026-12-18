"""CPU verification of a filename-only recovery; preserve the failed execution."""

import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import BASE, ROOT, digest, read, sha, storage_room, write


def main():
    old = read(BASE/'recovery_7259965/execution_plan.json')
    training = BASE/'training.py'
    before = (BASE/'recovery_7259965/training.py').read_text()
    after = training.read_text()
    wrong = "write(path.parent/'capacity_before_'+path.name+'.json',capacity)"
    fixed = "write(path.parent/('capacity_before_'+path.name+'.json'),capacity)"
    assert before.replace(wrong,fixed) == after and before != after
    for name,value in old['sources'].items():
        if name != str(training.relative_to(ROOT)):
            assert sha(ROOT/name)==value, name
    # Execute the actual corrected save helper with real tensor/AdamW storage on
    # a temporary filesystem, without loading Cosmos or invoking any GPU.
    from .test_cpu import Tiny,optimize,tests
    from v92_checkpoint_io.checkpoint import save,load
    proof = tests()
    function = next(n for n in ast.parse(after).body if isinstance(n,ast.FunctionDef) and n.name=='save_checked')
    @contextmanager
    def local_room():
        yield dict(fixture_only=True,projected_bytes=1)
    namespace = dict(storage_room=local_room,write=write,save=save)
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(training),'exec'),namespace)
    with TemporaryDirectory(prefix='cosmos-checkpoint-filename-') as temp:
        runtime=Tiny();opt=optimize(runtime)
        p=dict(identity_sha256='save_helper_fixture_only',sources={})
        path=Path(temp)/'checkpoint.pt.gz'
        receipt=namespace['save_checked'](path,runtime,opt,0,{},p)
        assert path.is_file() and (path.parent/('capacity_before_'+path.name+'.json')).is_file()
        assert load(receipt,runtime,p,opt)['step']==0
    proof['actual_corrected_save_helper_and_capacity_log_written']=True
    proof['save_helper_fixture_scope']='Temporary filesystem and tiny CPU model only; new full GPU checkpoint restore still required.'
    write(BASE/'recovery_7259965/cpu_verified.json',proof)
    p=dict(old)
    p.pop('identity_sha256')
    p['sources']=dict(old['sources'])
    p['sources'][str(training.relative_to(ROOT))]=sha(training)
    for path in (Path(__file__),BASE/'RECOVER_CPU.sbatch',BASE/'recovery_7259965/cpu_verified.json'):
        p['sources'][str(path.relative_to(ROOT))]=sha(path)
    p['execution_recovery']=dict(original_plan=old['identity_sha256'],failed_job='7259965',
        exact_change='Capacity log filename parentheses only; no model or update modification.',
        cpu_job=os.environ['SLURM_JOB_ID'],utc=datetime.now(timezone.utc).isoformat())
    p['identity_sha256']=digest(p)
    write(BASE/'execution_plan.json',p)
    with storage_room() as capacity:
        write(BASE/'recovery_7259965/admission.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],plan=p['identity_sha256'],
             tests=proof,capacity=capacity,original_sources_and_receipts_preserved=True,new_cosmos_updates=0))
    print('FILENAME_ONLY_RECOVERY_CPU_VERIFIED',p['identity_sha256'],flush=True)


if __name__=='__main__':
    main()
