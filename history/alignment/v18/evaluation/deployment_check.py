"""Real trained smoke checkpoints: loss-head removal preserves native sampled actions."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import time
from v18.teacher_contract import ROOT,HERE as BASE,allocation,sha

HERE=Path(__file__).resolve().parent


def load_check():
    p=json.loads((HERE/'deployment_check_plan.json').read_text())
    body={k:v for k,v in p.items() if k!='identity_sha256'}
    assert hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()==p['identity_sha256']
    for name,value in p['sources'].items():assert sha(ROOT/name)==value,name
    return p


def main():
    allocation();plan=load_check()
    import gc
    import random
    import numpy as np
    import torch
    from v18.student import SemanticRuntime
    from v18.driver import configure
    from v16.data import Windows
    from .deployment import restore_loss_free_policy
    assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    target=HERE/'deployment_check_summary.json';assert not target.exists();results=[];started=time.monotonic()
    training=json.loads((BASE/'training_plan.json').read_text());data=Windows('train');item=data.get(16)
    for model in plan['models']:
        out=HERE/'deployment_check_outputs'/model['mode'];out.mkdir(parents=True,exist_ok=True)
        random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        runtime=configure(SemanticRuntime(out,model['mode'],0,semantic_weight=training['semantic_weight'],inference=True),training,model['mode'],'smoke')
        assert runtime.semantic_cache is None;runtime._v18_audit_out=out
        state=restore_loss_free_policy(model['checkpoint'],runtime,16);del state
        runtime.model.eval().requires_grad_(False)
        predicted=runtime.predict_action(item['current'],81);expected=np.load(model['smoke_actions'])
        assert predicted.shape==(8,7) and np.array_equal(predicted,expected)
        assert not hasattr(runtime.model,'theia_projector') and runtime.teacher is None and runtime.semantic_cache is None
        results.append(dict(mode=model['mode'],checkpoint_sha256=model['checkpoint_sha256'],step=16,
                            current_sample=item['key'],native_seed=81,loaded_tensors=340,loss_head_removed=True,
                            exact_saved_smoke_actions_after_removal=True,online_teacher=False,target_cache_loaded=False,
                            normalized_and_denormalized_protocol='unchanged native inherited predictor'))
        print(json.dumps(results[-1]),flush=True);del runtime;gc.collect();torch.cuda.empty_cache()
    summary=dict(status='completed_real_native_loss_head_removal_check',GPU_job=os.environ['SLURM_JOB_ID'],
                 checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=plan['identity_sha256'],
                 elapsed_seconds=time.monotonic()-started,models=results,new_training=0,new_closedloop_rollouts=0,
                 evaluated_step=16,final5000_restore='not_run_pending_actual_training',goal_achieved=False)
    target.write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
