"""Measure exact native action and simulator-start portability on PACE L40S."""
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import traceback

import numpy as np
import torch

from v33.common import digest, now, sha, write
from v33.evaluate import array_hash, render_server
from v110_key_selected_evaluation.common import checked_plan
from v110_key_selected_evaluation.inference import restore
from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer
from wrappers.models import CurrentObservation


BASE = Path(__file__).resolve().parent


def current_from_save(path):
    with np.load(path,allow_pickle=False) as d:
        return CurrentObservation(d['image'],d['wrist_image'],d['proprio'],str(d['instruction'].item()))


def reset_only(case, out):
    """Use the official evaluation renderer and decline its first action request."""
    out.mkdir(parents=True)
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe()
    renderer = ctx.Process(target=render_server,args=(child,case['suite'],str(out/'renderer'),'cosmos_portability'))
    renderer.start()
    child.close()
    try:
        parent.send(('trial',case['spec'],str(out)))
        assert parent.poll(180), 'No initial observation from actual renderer'
        event,*values = parent.recv()
        assert event=='action' and values[1]==7, values
        current = values[0]
        state = np.load(out/'initial_sim_state.npy',allow_pickle=False)
        rendered = dict(image_sha256=array_hash(current.image),wrist_sha256=array_hash(current.wrist_image),
                        proprio_sha256=array_hash(current.proprio),instruction=current.instruction,
                        post_warmup_simulator_state_sha256=array_hash(state))
        parent.send(('decline_policy_actions', None))
        assert parent.poll(60), 'Renderer did not acknowledge the declined first action'
        done = parent.recv()
        assert done[0]=='error' and 'AssertionError' in done[1],done
        assert np.load(out/'actions.npy',allow_pickle=False).size==0
        raw = json.loads((out/'raw_initial_state_guard.json').read_text())
        assert raw['passed'] and raw['requested_init_state_id']==case['spec']['init_state_id']
        expected = json.loads(Path(case['canonical_start_reference']).read_text())
        return dict(actual=rendered,expected=expected,fields_exact={k:rendered[k]==expected[k] for k in expected},
                    policy_actions=0)
    finally:
        stop_renderer(renderer,parent)


def main():
    job = os.environ['SLURM_JOB_ID']
    line = subprocess.check_output(['scontrol','show','job','-o',job],text=True)
    fields = dict(part.split('=',1) for part in line.split() if '=' in part)
    assert tuple(fields[k] for k in ('Account','Partition','QOS'))==('ece','coc-gpu','coc-ice')
    assert torch.cuda.is_available() and torch.cuda.device_count()==1 and 'L40S' in torch.cuda.get_device_name(0)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    _, protocol = checked_plan()
    locked = json.loads((BASE/'plan.json').read_text())
    assert locked['identity_sha256']==digest({k:v for k,v in locked.items() if k!='identity_sha256'})
    assert locked['protocol_sha256']==protocol['identity_sha256']
    assert all(sha(BASE/name)==value for name,value in locked['sources'].items())
    by_id = {c['case_id']:c for c in protocol['cases']}
    out = BASE/f'GPU_{job}'
    out.mkdir()
    runtime, contract, model = restore(out/'runtime','none')
    assert model['sha256']==locked['checkpoint_sha256'] and not contract['online_teacher']
    samples = []
    for proof in locked['cases']:
        key = proof['case_id']
        assert sha(proof['observation'])==proof['observation_sha256'] and sha(proof['trace'])==proof['trace_sha256']
        current = current_from_save(proof['observation'])
        with torch.no_grad():
            action = runtime.predict_action(current,7)
        assert action.shape==(8,7) and np.isfinite(action).all()
        actual = array_hash(action)
        row = dict(case_id=key,action_sha256=actual,action_exact=actual==proof['expected_first_action_sha256'])
        assert sha(proof['executed_actions'])==proof['executed_sha256']
        executed = np.load(proof['executed_actions'],allow_pickle=False)
        assert executed.shape[0]>=8 and executed.shape[1]==7
        mapped = action.copy()
        mapped[:,6] = np.where(mapped[:,6]<.5,1,-1)
        delta = mapped.astype(np.float64)-executed[:8].astype(np.float64)
        row.update(executed_prefix_rms=float(np.sqrt(np.mean(delta**2))),
                   executed_prefix_gripper_matches=bool(np.array_equal(mapped[:,6],executed[:8,6])))
        try:
            row['reset'] = reset_only(by_id[key],out/key)
        except Exception:
            row['reset_error'] = traceback.format_exc()
        samples.append(row)
        write(out/'progress.json',dict(rows=samples,scored_rollouts=0))
        print('PORTABILITY',key,row['action_exact'],row.get('reset',{}).get('fields_exact'),flush=True)
    full = all(r['action_exact'] and r.get('reset') and all(r['reset']['fields_exact'].values()) for r in samples)
    write(out/'completed.json',dict(utc=now(),status='completed_l40s_compatibility_measurement',GPU_job=job,
          node=fields['NodeList'],exact_fixed_case_portability=bool(full),checkpoint_sha256=model['sha256'],
          rows=samples,policy_actions_executed=0,scored_rollouts=0,new_optimizer_updates=0,
          scope='Four previously scored fixture starts; exactness is a prerequisite for transferring existing H100 shards.'))


if __name__=='__main__':
    main()
