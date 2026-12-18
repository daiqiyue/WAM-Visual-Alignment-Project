"""Reuse the verified renderer/reset/action contract for the two v8 checkpoints."""
from pathlib import Path
from v7 import evaluate as core
from .train import runtime_factory

BASE=Path(__file__).resolve().parent

def runtime(out,mode,seed=0,inference=False):
    # Same startup parity test and exact metadata as training; no teacher exists.
    # Its fixed training-window check is separate from simulator conditioning.
    return runtime_factory(out,mode,seed)

def main():
    core.BASE=BASE;core.PLAN=BASE/'evidence/control2000_plan.json';core.Runtime=runtime
    original=core.write
    def provenance_write(path,value):
        if path.name=='metadata.json' and 'v6_contract' in value:
            value['source']='v8 exposed development, matched augmentation-only control'
        original(path,value)
    core.write=provenance_write
    core.main()

if __name__=='__main__':main()
