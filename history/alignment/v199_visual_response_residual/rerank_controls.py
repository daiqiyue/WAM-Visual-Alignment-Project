"""Check response-guided action ranking against stronger matched interaction controls."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v195_clean_action_response import screen as physical
from v197_visual_control_interaction import audit as data
from v198_response_guided_actions import judge, probe


WORK = Path(__file__).resolve().parent


def main(audit_job):
    slurm_done(audit_job)
    original_path=judge.BASE/'verified.json'
    original=physical.read(original_path)
    p=probe.checked()
    assert original['plan']==p['identity_sha256'] and original['only_original_clean']
    assert original['policy_updates']==original['new_rollouts']==0
    receipt=judge.BASE/f"GPU_{original['job']}"/'completed.json'
    report=physical.read(receipt)
    assert sha(receipt)==original['sources'][str(receipt)] and sha(report['source'])==report['sha256']
    _,train,holdout,sources=data.load_inputs(original['array'])
    assert all(original['sources'][f]==h for f,h in sources.items())
    with np.load(report['source'],allow_pickle=False) as raw:
        keys=raw['keys']; actions=raw['actions']; stats={k:raw[k] for k in ('min','max','mask')}
    assert np.array_equal(keys,p['keys'])
    arms=dict(body_interaction=(False,'state'), visual_body_interaction=(True,'state'))
    with patch.dict(judge.RESPONSE_ARMS,arms):
        new=judge.summarize(p,train,holdout,keys,actions,stats)
    for name in original['metrics']:
        assert new['metrics'][name]==original['metrics'][name] and new['choices'][name]==original['choices'][name]
    old=new['metrics']['visual_interaction']['moving']
    strong=all(old[k]<=p['qualifying_margin']*min(new['metrics'][a]['moving'][k] for a in arms) for k in ('full','first_four'))
    proof=WORK/'verified_candidate_control.json'
    assert not proof.exists()
    write(proof,dict(utc=now(),score_sources={str(original_path):sha(original_path),**sources},
                     only_original_clean=True,shared_assets_written=False,policy_updates=0,new_rollouts=0,
                     matched_strong_controls={name:new['metrics'][name] for name in arms},
                     visual_interaction_allowed_by_strong_control=bool(strong),
                     original_qualification=new['qualified'],qualifies_with_strong_control=bool(new['qualified'] and strong)))
    print({name:new['metrics'][name]['moving'] for name in arms},bool(new['qualified'] and strong),flush=True)


if __name__=='__main__':
    main(sys.argv[1])
