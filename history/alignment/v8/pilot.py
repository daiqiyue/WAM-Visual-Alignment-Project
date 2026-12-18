"""Independent2000-update paired pilot, gated by actual smoke and measured cost."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from . import train as smoke

BASE=Path(__file__).resolve().parent

def gate():
    plan=json.loads((BASE/'evidence/pilot2000_plan.json').read_text())
    for name,digest in plan['sources'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
    digests=[];cost=[];results=[]
    for mode in smoke.MODES:
        out=BASE/'outputs/smoke64_attempt0'/mode/'seed0'
        status=json.loads((out/'status.json').read_text())
        assert status['status']=='completed' and status['updates_completed']==64
        assert status['resume_test']['passed'] and status['inference_test']['exact_repeat']
        assert json.loads((out/'initial_parity.json').read_text())['passed']
        digests.append(json.loads((out/'initialization.json').read_text())['initial_action_and_bridge_sha256'])
        rows=[json.loads(line) for line in (out/'updates.jsonl').read_text().splitlines()]
        assert len(rows)==64
        d=rows[0]['diagnostics']
        assert d['future_initial_noise_exact'] and d['target_detached']
        assert d['consistency_gradient_actual_H17']>0 and d['action_gradient_actual_H17']>0
        assert d['consistency_has_no_direct_native_action_head_gradient']
        initial=json.loads((out/'validation_00000.json').read_text())
        final=json.loads((out/'validation_00064.json').read_text())
        # A coarse correctness guard, not evidence of control/generalization.
        assert final['mean_action_loss']<2*initial['mean_action_loss']
        seconds=float(np.median([r['seconds'] for r in rows[4:]]))
        cost.append(seconds)
        results.append(dict(mode=mode,median_update_seconds=seconds,diagnostics=d,
            initial_validation=initial['mean_action_loss'],final_validation=final['mean_action_loss']))
    assert len(set(digests))==1
    estimate=2000*sum(cost)*1.2+1000
    assert estimate<plan['training_max_GPU_seconds'],('Measured pilot cost exceeds cap',estimate)
    evidence=dict(passed=True,estimated_GPU_seconds=estimate,estimate_rule='sum median update seconds times2000 times1.2 plus1000 setup/validation reserve',
        results=results,shared_initial_head_sha256=digests[0],plan_sha256=plan['identity_sha256'])
    (BASE/'evidence/pilot_gate.json').write_text(json.dumps(evidence,indent=2)+'\n')
    return plan

def main():
    plan=gate();original=smoke.core.run
    def expanded(args,mode):
        args=copy.copy(args);args.label='full_data2000_attempt0';args.updates=2000
        assert args.resume is None
        return original(args,mode)
    smoke.core.run=expanded
    original_write=smoke.core.write
    def stage_write(path,value):
        if path.name=='protocol.json':value.update(pilot_plan_sha256=plan['identity_sha256'],inherit_smoke_weights=False)
        original_write(path,value)
    smoke.core.write=stage_write
    smoke.main()

if __name__=='__main__':main()
