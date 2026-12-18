"""Score visual and command-conditioned held-out physical motion readouts."""

import subprocess
import sys
from pathlib import Path

import numpy as np

from v33.common import now, sha, write
from v195_clean_action_response import screen as physical

from .probe import BASE, PHASES, checked


def fitted(train,holdout,donors):
    # Physical comparator columns end with 3 registered xyz features and log elapsed steps.
    def state(d):
        return np.column_stack((d['context'][:,:-4],d['context'][:,-1]))

    def design(d,visual,commands):
        pieces=[state(d)]
        if visual:
            pieces.append(d['vision'])
        if commands is not None:
            pieces.append(physical.command_features(commands))
        return np.column_stack(pieces)

    pairs = {
        'state_only': (False, None, None),
        'state_actions': (False, train['actions'], holdout['actions']),
        'vision_only': (True, None, None),
        'vision_actual_actions': (True, train['actions'], holdout['actions']),
        'vision_swapped_actions': (True, train['actions'], train['actions'][donors]),
    }
    return {key:physical.ridge(design(train,visual,train_action),train['target'],design(holdout,visual,test_action))
            for key,(visual,train_action,test_action) in pairs.items()}


def main(array):
    plan=checked()
    controller=subprocess.check_output(['sacct','-X','-n','-P','-j',array,'-o','JobIDRaw,JobID,State,ExitCode'],text=True)
    completed={}
    for line in controller.splitlines():
        raw,label,state,code=line.split('|')
        prefix,sep,index=label.partition('_')
        if prefix==array and sep and index.isdecimal():
            assert state=='COMPLETED' and code=='0:0'
            completed[PHASES[int(index)]]=raw
    assert set(completed)==set(PHASES)
    source=physical.read(physical.SOURCE)
    manifest=physical.read(physical.SPLIT)
    objects={name:i for i,name in enumerate(sorted({r['object'] for r in source['rows']['train']}))}
    episodes={int(Path(f).stem.split('_')[1]):(f,h) for f,h in source['sources'].items() if Path(f).name.startswith('episode_')}
    data={}
    proofs={}
    for phase in PHASES:
        path=BASE/f'GPU_{completed[phase]}_{phase}'/'completed.json'
        actual=physical.read(path)
        assert actual['plan']==plan['identity_sha256'] and actual['phase']==phase and actual['job']==completed[phase]
        assert actual['policy_updates']==actual['new_rollouts']==0 and actual['only_current_clean_images']
        assert actual['policy_weights_unchanged'] and actual['no_teacher'] and sha(actual['path'])==actual['sha256']
        proofs[str(path)]=sha(path)
        part=data[phase]=physical.samples(manifest,source['rows'][phase],episodes,phase,objects)
        with np.load(actual['path'],allow_pickle=False) as arrays:
            values = {tuple(k):v for k,v in zip(arrays['keys'],arrays['vision'],strict=True)}
        assert set(values)=={tuple(key[:2]) for key in part['keys']} and len(values)==actual['keys']
        part['vision']=np.asarray([values[tuple(r[:2])] for r in part['keys']])
    train,holdout=(data[p] for p in PHASES)
    donors,_=physical.matching(train,holdout)
    predictions=fitted(train,holdout,donors)
    primary=physical.score(holdout,dict(predictions,actual_actions=predictions['vision_actual_actions'],
                 state_no_commands=predictions['state_only'],state_only=predictions['state_actions'],
                 swapped_train_actions=predictions['vision_swapped_actions']))
    output=BASE/'verified.json'
    assert not output.exists()
    write(output,dict(utc=now(),array=array,plan=plan['identity_sha256'],sources=proofs,primary=primary,
                      primary_interpretation='actual vision plus commands against state plus commands and vision plus matched swapped commands',
                      targets=holdout['target'].tolist(),predictions={k:v.tolist() for k,v in predictions.items()},
                      online_inputs='current native visual memory, past observed proprio, task candidate object ID and proposed action chunk',
                      true_object_coordinates_for_online_readout=False,policy_updates=0,new_rollouts=0))
    print(primary,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
