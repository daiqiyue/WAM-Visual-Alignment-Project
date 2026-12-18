"""Minimal real MuJoCo reproduction of missing model-level semantic visibility."""
from contextlib import contextmanager
from types import SimpleNamespace as NS
import json
import sys
import numpy as np
import mujoco
from v24.replay_clean_qualification6.full_data import copy_full_data,snapshot,exact_snapshot
from .semantic_probe import semantic_links,native_visibility,SemanticSensorTimeProbe,KEYS,latest_camera_checks


@contextmanager
def preserve_numpy():
    state=np.random.get_state()
    try:yield
    finally:np.random.set_state(state)


def fixture():
    xml='''<mujoco><asset><texture name="floor_texture" type="2d" builtin="flat" rgb1="COLOR" width="4" height="4"/>
    <material name="floor_material" texture="floor_texture"/></asset><worldbody>
    <geom name="floor" type="plane" material="floor_material" size="1 1 .1"/>
    <site name="burner" rgba="1 0 0 0"/><site name="unrelated" rgba="0 1 0 .3"/>
    <body><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>'''
    models=[mujoco.MjModel.from_xml_string(xml.replace('COLOR',c)) for c in ['.5 .5 .5','.4 .2 .1']]
    data=[mujoco.MjData(m) for m in models]
    for m,d in zip(models,data):mujoco.mj_forward(m,d)
    models[0].site_rgba[0,3]=1
    before=snapshot(data[0]);copy_full_data(models[0],data[0],data[1])
    assert models[0].site_rgba[0,3]==1 and models[1].site_rgba[0,3]==0
    assert exact_snapshot(data[1],before)
    source_returns={};target_returns={};calls=[0,0]
    def environment(index):
        model,d=models[index],data[index]
        sensors={}
        for key in KEYS:
            def sensor(cache,key=key):
                if index==1:np.random.random();calls[1]+=1
                else:calls[0]+=1
                value=(np.full((2,2,3),int(model.site_rgba[0,3]*255),np.uint8)
                       if 'image' in key else np.array([d.qpos[0]],np.float64))
                (source_returns if index==0 else target_returns)[key]=value
                return value
            sensor.__modality__='image' if 'image' in key else 'proprio';sensors[key]=NS(_sensor=sensor)
        obj=NS(object_properties={'vis_site_names':{'burner':('burner',bool(index==0))}})
        return NS(env=NS(visualization_sites_list=['stove','stove'],get_object=lambda name:obj,_observables=sensors),
                  sim=NS(model=NS(_model=model,site_name2id=lambda name:mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,name)),
                         data=NS(_data=d,cam_xpos=d.cam_xpos,cam_xmat=d.cam_xmat),
                         _render_context_offscreen=NS(gl_ctx=NS(make_current=lambda:None))))
    src,dst=environment(0),environment(1);links=semantic_links(src,dst)
    assert len(links)==1
    tex=models[1].tex_rgb.copy();rgba=models[1].site_rgba.copy();source_rgba=models[0].site_rgba.copy()
    with native_visibility(src,dst,links):
        assert models[1].site_rgba[0,3]==1
        assert np.array_equal(models[1].site_rgba[1],rgba[1])
        assert np.array_equal(models[1].tex_rgb,tex)
    assert np.array_equal(models[1].site_rgba,rgba) and np.array_equal(models[0].site_rgba,source_rgba)
    probe=SemanticSensorTimeProbe(src,dst,preserve_numpy);probe.install();probe.active=128
    assert all(src.env._observables[k]._sensor.__modality__ == ('image' if 'image' in k else 'proprio') for k in KEYS)
    assert all(dst.env._observables[k]._sensor.__modality__ == 'image' for k in ['agentview_image','robot0_eye_in_hand_image'])
    rng=np.random.get_state();values={k:src.env._observables[k]._sensor({}) for k in KEYS}
    assert all(values[k] is source_returns[k] for k in KEYS)
    canonical=probe.capture(128,values)
    assert all(np.array_equal(canonical[k],values[k]) for k in KEYS)
    now=np.random.get_state();assert np.array_equal(rng[1],now[1]) and rng[2:]==now[2:]
    assert all(not r['legacy_and_corrected_pixels_equal'] for r in probe.semantic_checks)
    assert exact_snapshot(data[0],before) and np.array_equal(models[1].tex_rgb,tex)
    # With equal visibility the exact old sensor object is returned without another render.
    models[0].site_rgba[0,3]=0;probe.active=136;calls_before=calls[1]
    for k in KEYS:src.env._observables[k]._sensor({})
    assert calls[1]-calls_before==5
    assert all(r['unchanged_path_returns_identical_object'] for r in probe.semantic_checks[-2:])
    probe.active=0
    for _ in range(10):
        for k in KEYS:src.env._observables[k]._sensor({})
    latest=latest_camera_checks(probe.semantic_checks,[0,128,136]);assert len(latest)==6
    assert len(probe.semantic_checks)==24
    probe.close()
    return dict(passed=True,original_MjData_copy_does_not_copy_model_site_alpha=True,
                declared_burner_only_visibility_synchronized=True,duplicate_object_declarations_deduplicated=True,unrelated_site_and_background_texture_unchanged=True,
                source_model_and_all_checked_data_unchanged=True,canonical_model_restored_after_render=True,
                native_sensor_return_identity_and_modality_preserved=True,RNG_exact=True, repeated_warmup_uses_last_per_camera_sample=True,
                equal_visibility_exact_old_return_no_extra_render=True,missing_visibility_reproduced_on_real_MuJoCo=True,
                GPU_compute=0,policy_calls=0,training_updates=0)


if __name__=='__main__':
    value=fixture()
    with open(sys.argv[1],'x') as f:json.dump(value,f,indent=2)
    print(value)
