"""Exact prefix/state/contract checks before reusing an old no-alignment model.

Failure to meet any predeclared check selects fresh baseline training; it is
never repaired by choosing a numerical tolerance after examining differences.
"""
import gzip,io,json
from pathlib import Path
import torch
from v33.common import ROOT,sha
from v34.verify_training import same_values
from v6.data import Windows


def audit(qualification):
    b=ROOT/'alignment/v72_native_anchor'
    oldpath=b/'qualification_attempt0/none/latest.pt'
    old=torch.load(oldpath,map_location='cpu',weights_only=False)
    rec=qualification['checkpoint']
    with gzip.open(rec['path'],'rb') as f:new=torch.load(io.BytesIO(f.read()),map_location='cpu',weights_only=False)
    oldproof=json.loads((b/'qualification_verified.json').read_text())
    keys=set(old['parameters']);checks={
        'old16_source_SHA':sha(oldpath)==oldproof['arms']['none']['checkpoint_sha256'],
        'new16_source_SHA':sha(rec['path'])==rec['sha256'],
        'same_initial_trainable_hash':qualification['common_initial_trainables_sha256']==oldproof['common_initial_trainables_sha256'],
        'same_parameter_names':keys==set(new['parameters']),
        'all16_parameters_exact':same_values(old['parameters'],new['parameters']),
        'optimizer_exact':same_values(old['optimizer'],new['optimizer']),
        'RNG_exact':same_values(old['rng'],new['rng']),
        'coverage_exact':same_values(old['coverage'],new['coverage']),
        'both_retained_step16':old['step']==new['step']==16,
    }
    rows_old=[json.loads(s) for s in (b/'qualification_attempt0/none/updates.jsonl').read_text().splitlines()]
    rows_new=[json.loads(s) for s in (Path(rec['path']).parent/'updates.jsonl').read_text().splitlines()]
    pairs=[('sample','sample'),('action_loss','action_loss'),('video_loss','video_loss'),('grad_norm','gradient_norm')]
    checks['all16_observed_updates_exact']=len(rows_old)==len(rows_new)==16 and all(all(a[k]==z[j] for k,j in pairs) for a,z in zip(rows_old,rows_new))
    checkpoints=[]
    data=Windows('train')
    for step in [2500,5000]:
        proof=json.loads((b/f'none_{step}_verified.json').read_text());path=Path(proof['checkpoint'])
        x=torch.load(path,map_location='cpu',weights_only=False)
        checks[f'checkpoint{step}_sha']=sha(path)==proof['checkpoint_sha256']
        checks[f'checkpoint{step}_step_names']=x['step']==step and set(x['parameters'])==keys
        checks[f'checkpoint{step}_FP32finite']=all(p.dtype==torch.float32 and torch.isfinite(p).all() for p in x['parameters'].values())
        checks[f'checkpoint{step}_C0_same']=x['initialization']['C0']==new['initialization']['C0']
        checks[f'checkpoint{step}_native_action_bridge_init_same']=x['initialization']['initial_action_and_bridge_sha256']==new['initialization']['initial_action_and_bridge_sha256']
        checks[f'checkpoint{step}_optimizer_protocol']=all(g['lr']==1e-5 and tuple(g['betas'])==(.9,.95) and g['weight_decay']==1e-8 for g in x['optimizer']['param_groups'])
        expected={f"episode{data.spec(i)['episode_index']}:frame{data.spec(i)['frame']}" for i in range(step)}
        checks[f'checkpoint{step}_clean_coverage']=set(x['coverage']['windows'])==expected and len(x['coverage']['episodes'])==308
        originaldir=b/'main_outputs'/f'none_to{step:05d}_attempt0'
        checkpoints.append(dict(step=step,path=str(path),sha256=proof['checkpoint_sha256'],
            proof=str(b/f'none_{step}_verified.json'),coverage=x['coverage'],
            original_validation=str(originaldir/f'validation_{step:05d}.json'),
            original_validation_sha256=sha(originaldir/f'validation_{step:05d}.json')))
        del x
    return dict(admitted=all(checks.values()),checks=checks,checkpoints=checkpoints,
        scope='Exact actual16-update parameters/AdamW/RNG and all16 scalar updates; same native C0/input/trainable scope/seeds/optimizer/data rules, verified original2500/5000. Different unused frozen readout is absent here and never an action input.',
        rule='All exact; any failure means train fresh none independently. GPU cold restoration/full142 validation must still agree before results can be used.',
        old16=str(oldpath),new16=rec['path'],old_results_overwritten=False,baseline_new_training_if_admitted=0)


def load_old(runtime,checkpoint):
    """Strict explicit adapter for existing weights; no serialization rewrite."""
    assert sha(checkpoint['path'])==checkpoint['sha256']
    x=torch.load(checkpoint['path'],map_location='cpu',weights_only=False)
    assert x['step']==checkpoint['step']
    assert x['initialization']['C0']==runtime.initialization['C0']
    assert x['initialization']['initial_action_and_bridge_sha256']==runtime.initialization['initial_action_and_bridge_sha256']
    own={n:p for n,p in runtime.model.named_parameters() if p.requires_grad}
    assert set(own)==set(x['parameters'])
    with torch.no_grad():
        for name,p in own.items():
            q=x['parameters'][name];assert q.dtype==p.dtype and q.shape==p.shape and torch.isfinite(q).all(),name
            p.copy_(q)
            assert torch.equal(p.detach().cpu(),q),name
    return x
