"""Fixed final model only; a resource yield or old score is not qualification."""
import copy
import string


def selected_record(proof,p):
    assert proof['status']=='completed_fresh_full_multilayer_head20000_GPU_CPU_verified'
    r=proof['result']
    assert r['status']=='completed_fresh_head20000_GPU_pending_CPU'
    assert r['updates']==p['updates']==20000 and r['plan_sha256']==p['identity_sha256']
    assert r['head_contract']==p['head_contract']
    assert r['frozen_C0_encoder'] and not r['online_teacher'] and r['visual_alignment_loss'] is None
    assert r['initial_head_sha256']==p['initial_head_sha256']!=r['final_head_sha256']
    q=r['qualification16']
    assert q['retained_updates']==16 and q['FP32_parameters_optimizer_RNG_nextupdate_exact']
    assert q['actual8readers_memory_tokens']==2352 and q['frozen_C0_gradients_absent']
    assert {v['step'] for v in r['validation_points']}=={0,1000,2500,5000,10000,15000,20000}
    assert all(v['windows']==142 and v['episodes']==71 for v in r['validation_points'])
    assert r['coverage']['unique_episodes']==308 and r['coverage']['training_window_exposures']==640000
    assert r['coverage']['action_noise_evaluations']==2560000
    cp=r['checkpoint']
    assert cp['step']==20000 and cp['role']=='final20000'
    assert cp['parameter_sha256']==r['final_head_sha256']
    assert all(cp['restore'][k] for k in ['parameters_exact','normalized_actions_exact','physical_actions_exact'])
    assert cp['optimizer_exact_resume_available']==(r['resource_guard_checkpoints']==0)
    assert r['resource_guard_checkpoints'] in [0,1]
    return cp


def adopt_cache_identity(initialization,result):
    """Adopt verified training metadata, never rebuild a training feature cache."""
    assert 'cache_identity' not in initialization
    cache=result['cache']
    assert cache['windows'] in [2500,5000] and cache['episodes']==308
    assert cache['validation_windows']==142 and cache['validation_episodes']==71
    assert cache['hidden_state_disk_writes']==0 and cache['real_future_images_in_input'] is False
    for key in ['train_sha256','validation_sha256']:
        value=cache[key]
        assert isinstance(value,str) and len(value)==64 and all(c in string.hexdigits for c in value)
    value=copy.deepcopy(initialization)
    value['cache_identity']=dict(train=cache['train_sha256'],validation=cache['validation_sha256'],windows=cache['windows'])
    return value
