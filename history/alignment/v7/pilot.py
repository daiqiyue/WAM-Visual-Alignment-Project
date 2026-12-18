"""Matched2000-update development runs after the actual three-arm smoke gate."""
import copy
import json
from . import train as smoke
from .runtime import BASE

def main():
    runs=[('smoke64_attempt0','warm_baseline'),('smoke64_attempt1','warm_dinov2'),
          ('smoke64_attempt1','warm_theia')]
    hashes=[]
    for label,mode in runs:
        out=BASE/'outputs'/label/mode/'seed0'
        status=json.loads((out/'status.json').read_text())
        assert status['status']=='completed' and status['updates_completed']==64
        assert status['resume_test']['passed'] and status['inference_test']['exact_repeat']
        assert json.loads((out/'initial_parity.json').read_text())['passed']
        hashes.append(json.loads((out/'initialization.json').read_text())['initial_action_and_bridge_sha256'])
    assert len(set(hashes))==1,'Smoke arms did not share action initialization'
    original=smoke.core.run;injected=False
    def expanded(args,mode):
        nonlocal injected
        args=copy.copy(args);args.label='full_data2000_attempt0';args.updates=2000
        if not injected:
            injected=True;original(args,'warm_baseline')
        return original(args,mode)
    smoke.core.run=expanded
    smoke.main()

if __name__=='__main__':main()
