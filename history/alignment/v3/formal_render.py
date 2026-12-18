"""Observe Plus state after its native ten warmup steps; physics calls unchanged."""
from .common import *
import numpy as np
from .evaluate import render_server as original_server

def render_server(pipe,suite,root,name):
 if suite=='plus':
  import evaluate_plus
  original_run=evaluate_plus.run
  def recorded_run(policy,spec,dest,record_video=True):
   # The original server has already selected the Plus package/config before
   # invoking this function. The original evaluator imports this constructor.
   import libero.libero.envs as environments
   original_class=environments.OffScreenRenderEnv
   class RecordingRenderEnv(original_class):
    def __init__(self,*args,**kwargs):
     self._v3_warmup_count=None
     super().__init__(*args,**kwargs)
    def set_init_state(self,state):
     result=super().set_init_state(state);self._v3_warmup_count=0;return result
    def step(self,action):
     result=super().step(action)
     if self._v3_warmup_count is not None:
      self._v3_warmup_count+=1
      if self._v3_warmup_count==10:np.save(Path(dest)/'initial_sim_state.npy',self.sim.get_state().flatten())
     return result
   environments.OffScreenRenderEnv=RecordingRenderEnv
   try:return original_run(policy,spec,dest,record_video=record_video)
   finally:environments.OffScreenRenderEnv=original_class
  evaluate_plus.run=recorded_run
 original_server(pipe,suite,root,name)
