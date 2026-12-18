def qualify_arm(out,arm,p,targeter,teacher):
    log=out/arm;log.mkdir()
    runtime,opt=reference.restore(log/'runtime',p)
    initial=fingerprint(runtime.model);assert initial==p['initialization']['fingerprint']
    data=Windows('train');fixture=Windows('validation').get(0)['current']
    rows=[];seconds=[]
    with (log/'updates.jsonl').open('x',buffering=1) as stream:
        for row in p['schedule'][:16]:
            tick=perf_counter()
            record=training_core.update(runtime,opt,data,row,p['mode'],p['mean_weight'],targeter,teacher)
            torch.cuda.synchronize();seconds.append(perf_counter()-tick);rows.append(record)
            stream.write(json.dumps(record)+'\n')
            progress(dict(job=os.environ['SLURM_JOB_ID'],status='running',arm=arm,step=record['step']))
            print('MEAN_ACTUAL_UPDATE',arm,record['step'],record['action'],record['mean_loss'],flush=True)
    coverage=data.coverage_report();fp=fingerprint(runtime.model);assert fp!=initial
    bundle=save_bundle(arm,runtime,opt,10016,coverage,p,weights_snapshot=True)
    saved=reference.state(runtime,opt)
    action=runtime.predict_action(fixture,81)
    assert action.shape==(8,7) and np.isfinite(action).all()
    assert same_values(saved,reference.state(runtime,opt))
    fixed=runtime.fixed_reference;del runtime.fixed_reference
    np.testing.assert_array_equal(action,runtime.predict_action(fixture,81))
    runtime.fixed_reference=fixed;del fixed
    assert same_values(saved,reference.state(runtime,opt))
    first=training_core.update(runtime,opt,data,p['schedule'][16],p['mode'],p['mean_weight'],targeter,teacher)
    expected=reference.state(runtime,opt)
    load(bundle['recovery'],runtime,p,opt)
    second=training_core.update(runtime,opt,data,p['schedule'][16],p['mode'],p['mean_weight'],targeter,teacher)
    assert first==second and same_values(expected,reference.state(runtime,opt))
    dispose(runtime);del runtime,opt,data;gc.collect();torch.cuda.empty_cache()
    cold,cold_opt=reference.restore(log/'cold_runtime',p)
    # Start cold from C0, then load weights-only for actual inference equality.
    assert load(bundle['permanent'],cold,p)['step']==10016
    assert fingerprint(cold.model)==fp
    np.testing.assert_array_equal(action,cold.predict_action(fixture,81))
    assert load(bundle['recovery'],cold,p,cold_opt)['step']==10016
    assert same_values(saved,reference.state(cold,cold_opt))
    assert reference.reference_fingerprint(cold)==initial
    np.testing.assert_array_equal(action,cold.predict_action(fixture,81))
    third=training_core.update(cold,cold_opt,Windows('train'),p['schedule'][16],p['mode'],p['mean_weight'],targeter,teacher)
    assert first==third and same_values(expected,reference.state(cold,cold_opt))
    load(bundle['recovery'],cold,p,cold_opt)
    assert same_values(saved,reference.state(cold,cold_opt))
    assert cold.teacher is None and cold.model.action_model._memories is None
    assert cold.model.action_model.routing_trace==list(range(8))
    np.testing.assert_array_equal(action,cold.predict_action(fixture,81))
    assert same_values(saved,reference.state(cold,cold_opt))
    assert cold.model.action_model.routing_trace==list(range(8))*4
    parameters=[v for v in cold.model.parameters() if v.requires_grad]
    assert len(parameters)==336 and sum(v.numel() for v in parameters)==8160256
    assert all(v.dtype==torch.float32 for v in parameters)
    assert all(not v.requires_grad and v.grad is None for v in targeter.buffers.values())
    result=dict(job=os.environ['SLURM_JOB_ID'],arm=arm,mode=p['mode'],plan=p['identity_sha256'],
        initial_fingerprint=initial,checkpoint_fingerprint=fp,step=10016,
        retained_new_updates=16,actual_optimizer_calls=19,discarded_probe_updates=3,
        bundle=bundle,coverage=coverage,full_state_sha256=digest_state(saved),
        hot_restore_next_update_exact=True,cold_restore_next_update_exact=True,
        full_parameter_AdamW_RNG_restore_exact=True,weights_only_cold_inference_exact=True,
        weights_only_exact_training_resume_available=False,reference_removed_inference_exact=True,
        physical_action_shape=[8,7],teacher_readout_not_in_policy=True,
        original784tokens_8readers_4sampling_steps=True,trainable_tensors=336,FP32_trainable_parameters=8160256,
        first_update=rows[0],last_update=rows[-1],retained_update_seconds=seconds,
        teacher_cost=teacher.cost() if teacher else None,
        updates_path=str(log/'updates.jsonl'),updates_sha256=sha(log/'updates.jsonl'),
        new_rollouts=0,long_training_admitted=False)
    write(log/'completed.json',result)
    dispose(cold);del cold,cold_opt,saved,expected,parameters;gc.collect();torch.cuda.empty_cache()
    return result
