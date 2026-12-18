"""Process-local opt-in renderer for new manifests with a verified replay."""

from pathlib import Path

from v33.common import ROOT, sha, write

from .exact_glass import build_fast
from .verify_cpu import BASE, VENDOR, read


def load_contract(contract):
    p=read(contract)
    assert p['status']=='qualified_exact_noise48_opt_in' and p['severity']==8
    assert p['vendor_sha256']==sha(VENDOR) and sha(p['library'])==p['library_sha256']
    assert sha(p['replay'])==p['replay_sha256'] and sha(__file__)==p['renderer_sha256']
    assert sha(ROOT/'alignment/v33/evaluate.py')==p['canonical_renderer_sha256']
    return p


def render_server(pipe,suite,root,name,contract):
    """Keep native rendering, actions and all other corruptions unchanged."""
    from v33.evaluate import render_server as original
    if suite!='plus':
        return original(pipe,suite,root,name)

    import bind_egl_cuda

    p=load_contract(contract)
    bind=bind_egl_cuda.bind_egl_to_current_cuda
    audit_path=Path(root)/'approved_glass_engine.json'

    def after_binding(out):
        proof=bind(out)
        # The native service inserts the original Plus package before binding.
        import libero.libero.envs.env_wrapper as wrapper

        assert Path(wrapper.__file__).resolve()==VENDOR.resolve()
        old=wrapper.glass_blur
        fast=build_fast(p['library'],old)

        def glass(image,severity=1):
            return fast(image,severity) if severity==p['severity'] else old(image,severity)

        wrapper.glass_blur=glass
        write(audit_path,dict(qualification_sha256=sha(contract),native_binding=proof,
                              original_render_path_unchanged=True,only_glass_severity=8))
        return proof

    # This override is confined to the spawned renderer process. Loading the
    # vendor wrapper after EGL binds avoids changing its import/GL order.
    bind_egl_cuda.bind_egl_to_current_cuda=after_binding
    try:
        return original(pipe,suite,root,name)
    finally:
        bind_egl_cuda.bind_egl_to_current_cuda=bind
