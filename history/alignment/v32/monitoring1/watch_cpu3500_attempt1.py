"""Durable CPU observer; only receipt filename differs from qualified parent."""
import inspect
import json
import os
import hashlib
from pathlib import Path
from . import watch as parent

def main():
    source=inspect.getsource(parent.main)
    old="receipt=HERE/'evidence'/f'observation{args.step:05d}.json'"
    new="receipt=HERE/'evidence'/f'observation{args.step:05d}_attempt1.json'"
    assert source.count(old)==1
    derived=source.replace(old,new)
    proof=dict(CPU_job=os.environ['SLURM_JOB_ID'],parent_source_sha256=hashlib.sha256(Path(parent.__file__).read_bytes()).hexdigest(),wrapper_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),derived_function_sha256=hashlib.sha256(derived.encode()).hexdigest(),only_receipt_filename_changed=True,new_GPU_jobs=0,new_rollouts=0)
    with (parent.HERE/'evidence/observer3500_attempt1_runtime_binding.json').open('x') as f:json.dump(proof,f,indent=2);f.write('\n')
    namespace=dict(vars(parent));exec(compile(derived,'v32_same_qualified_observer_unique_attempt1_receipt','exec'),namespace)
    namespace['main']()
if __name__=='__main__':main()
