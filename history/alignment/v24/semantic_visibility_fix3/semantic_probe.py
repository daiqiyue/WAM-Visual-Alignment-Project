"""Keep native task-state visual sites while changing static background appearance."""
from contextlib import contextmanager
from functools import wraps
import hashlib
import numpy as np
from v24.replay_clean_qualification6.sensor_probe import SensorTimeProbe, KEYS


def semantic_links(source, canonical):
    names=source.env.visualization_sites_list
    assert set(names)==set(canonical.env.visualization_sites_list)
    src,dst=source.sim.model._model,canonical.sim.model._model
    links=[]
    for name in sorted(set(names)):
        a=source.env.get_object(name).object_properties['vis_site_names']
        b=canonical.env.get_object(name).object_properties['vis_site_names']
        assert set(a)==set(b)
        for logical,(site,_) in a.items():
            assert b[logical][0]==site
            i=source.sim.model.site_name2id(site);j=canonical.sim.model.site_name2id(site)
            assert np.array_equal(src.site_rgba[i,:3],dst.site_rgba[j,:3])
            for field in ['site_type','site_bodyid','site_pos','site_quat','site_size','site_group']:
                assert np.array_equal(getattr(src,field)[i],getattr(dst,field)[j]),(site,field)
            links.append(dict(object=name,logical=logical,site=site,source_index=i,canonical_index=j))
    assert len({r['canonical_index'] for r in links})==len(links)
    return links


@contextmanager
def native_visibility(source,canonical,links):
    src,dst=source.sim.model._model,canonical.sim.model._model
    before=dst.site_rgba.copy();original=src.site_rgba.copy()
    try:
        for r in links:dst.site_rgba[r['canonical_index'],3]=src.site_rgba[r['source_index'],3]
        expected=before.copy()
        for r in links:expected[r['canonical_index'],3]=original[r['source_index'],3]
        assert np.array_equal(dst.site_rgba,expected)
        yield
    finally:
        dst.site_rgba[:]=before
        assert np.array_equal(src.site_rgba,original)
        assert np.array_equal(dst.site_rgba,before)


class SemanticSensorTimeProbe(SensorTimeProbe):
    def __init__(self,source,canonical,rng_context):
        super().__init__(source,canonical,rng_context)
        self.links=semantic_links(source,canonical)
        self.semantic_checks=[]
        self.canonical_originals={}
        self.first_difference=None
        self.legacy_buffers={}

    def install(self):
        assert not self.installed
        for key in ['agentview_image','robot0_eye_in_hand_image']:
            observable=self.canonical.env._observables[key];original=observable._sensor
            self.canonical_originals[key]=original

            @wraps(original)
            def observed(cache,key=key,original=original):
                legacy=original(cache)
                src,dst=self.source.sim.model._model,self.canonical.sim.model._model
                changed=[r for r in self.links if src.site_rgba[r['source_index'],3]!=dst.site_rgba[r['canonical_index'],3]]
                if changed:
                    with native_visibility(self.source,self.canonical,self.links):corrected=original(cache)
                else:
                    # Exact old return object: no extra renderer call or model mutation.
                    corrected=legacy
                self.legacy_buffers.setdefault(self.active,{})[key]=legacy.copy()
                equal=bool(np.array_equal(legacy,corrected))
                if not equal and self.first_difference is None:
                    self.first_difference=dict(preaction=self.active,key=key,legacy=legacy.copy(),corrected=corrected.copy())
                self.semantic_checks.append(dict(preaction=self.active,key=key,semantic_sites=[r['site'] for r in self.links],
                    native_alphas=[float(src.site_rgba[r['source_index'],3]) for r in self.links],
                    legacy_alphas=[float(dst.site_rgba[r['canonical_index'],3]) for r in self.links],
                    changed_site_alphas=len(changed),legacy_and_corrected_pixels_equal=equal,
                    legacy_sha256=hashlib.sha256(legacy.tobytes()).hexdigest(),
                    corrected_sha256=hashlib.sha256(corrected.tobytes()).hexdigest(),
                    canonical_site_model_restored=True,source_visual_model_unchanged=True,
                    unchanged_path_returns_identical_object=corrected is legacy))
                return corrected

            observable._sensor=observed
        super().install()

    def close(self):
        super().close()
        for key,original in self.canonical_originals.items():self.canonical.env._observables[key]._sensor=original
        self.canonical_originals={}


def latest_camera_checks(events,steps):
    """Mirror native observable cache: keep the last actual sample per read/key."""
    keys=['agentview_image','robot0_eye_in_hand_image']
    expected={(step,key) for step in steps for key in keys}
    actual={}
    for row in events:
        pair=(row['preaction'],row['key']);assert pair in expected
        actual[pair]=row
    assert set(actual)==expected
    return [actual[(step,key)] for step in steps for key in keys]
