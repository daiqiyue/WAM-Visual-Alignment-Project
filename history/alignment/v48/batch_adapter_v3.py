"""Match DA3 API._prepare_model_inputs batch dimension; retain exact processor pixels."""
from v48.alias_loader_v2 import install as install_aliases

def install():
    install_aliases()
    import depth_anything_3.utils.io.input_processor as source
    original=source.InputProcessor
    assert not getattr(original,'adds_API_batch',False)
    class APIMatchingInputProcessor(original):
        adds_API_batch=True
        def __call__(self,*args,**kwargs):
            images,ext,intr=super().__call__(*args,**kwargs)
            assert images.ndim==4 and images.shape[1]==3
            # Exact same [None] operation as pinned API._prepare_model_inputs.
            return images[None],ext,intr
    source.InputProcessor=APIMatchingInputProcessor
    return original,APIMatchingInputProcessor
