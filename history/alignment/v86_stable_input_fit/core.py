"""One freezing factor and a separate random-head initialization control."""
import hashlib,json
import torch
from v33.common import ROOT,SHARED,write,sha,digest
from v84_head_fit.core import build as original_build,make_optimizer

BASE=ROOT/'alignment/v86_stable_input_fit'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v86_stable_input_fit'
CONDITIONS=('joint_reference','fixed_nonhead_reference','fixed_nonhead_random')


def plan():
    p=json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    return p


def named_digest(parameters):
    h=hashlib.sha256()
    for name,q in parameters.items():
        h.update(name.encode());h.update(q.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def configure_optimizer(rt,opt,condition):
    assert condition in CONDITIONS
    candidates={n:q for n,q in rt.model.named_parameters() if q.requires_grad and not n.startswith('action_model.native.')}
    fixed=condition!='joint_reference'
    if fixed:
        del opt
        for q in candidates.values():q.requires_grad_(False)
        active=[q for q in rt.model.action_model.native.parameters() if q.requires_grad]
        opt=torch.optim.AdamW([dict(name='native_head',params=active,lr=1e-5)],betas=(.9,.95),weight_decay=1e-8)
        groups=[dict(name='native_head',lr=1e-5,parameters=sum(q.numel() for q in active),
                     parameter_names=[n for n,q in rt.model.named_parameters() if q.requires_grad])]
    else:groups=rt.initialization['optimizer_groups']
    return opt,candidates,groups


def build(out,condition,p):
    assert condition in CONDITIONS
    rt,opt=original_build(out,'learned32','random_full' if condition=='fixed_nonhead_random' else 'reference_full',p)
    opt,candidates,groups=configure_optimizer(rt,opt,condition)
    initial_nonhead=named_digest(candidates)
    fixed=condition!='joint_reference'
    assert sum(q.numel() for q in rt.model.action_model.native.parameters() if q.requires_grad)==163548680
    rt.initialization=dict(version='v86_stable_input_fit',base_initialization=rt.initialization,
        plan_sha256=p['identity_sha256'],condition=condition,fixed_nonhead=fixed,
        frozen_previously_trainable_parameter_names=list(candidates) if fixed else [],
        initial_nonhead_parameter_sha256=initial_nonhead,actual_optimizer_groups=groups,
        actor_parameters=163548680,actor_LR=1e-5,clip=1.,sampler_compute='originalBF16',
        warmup_diagnostic_only=True,alignment_loss_applied=False,
        frozen_scope_reason='controlled input-drift diagnostic, not a GPU memory workaround or an AGRA result')
    write(__import__('pathlib').Path(out)/'initialization_v86.json',rt.initialization)
    assert rt.teacher is None
    assert {id(q) for g in opt.param_groups for q in g['params']}=={id(q) for q in rt.model.parameters() if q.requires_grad}
    return rt,opt,candidates
