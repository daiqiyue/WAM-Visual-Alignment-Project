"""Compose two original action denoisers on the same current noisy chunk."""

import numpy as np
import torch

from v326_native_wrist_checkpoint_mix import mix


def velocity(head, memories, physical_state, actions, timestep):
    native = head.native
    state = native.state_encoder(physical_state.to(native.dtype))
    timing = torch.full((actions.shape[0],),timestep,device=actions.device)
    tokens = native.action_encoder(actions,timing)
    if native.config.add_pos_embed:
        positions = torch.arange(tokens.shape[1],dtype=torch.long,device=tokens.device)
        tokens = tokens+native.position_embedding(positions).unsqueeze(0)
    with head.routed(memories):
        result = native.model(hidden_states=torch.cat((state,tokens),dim=1),
                              encoder_hidden_states=memories[0],timestep=timing)
        field = native.action_decoder(result)[:,-native.action_horizon:]
        assert head.routing_trace==list(range(8))
    return field


def integrate(initial, steps, field, fraction):
    actions = initial
    for i in range(steps):
        if fraction==0. or fraction==1.:
            v = field("anchor" if fraction==0. else "donor",actions,i)
        else:
            a = field("anchor",actions,i)
            b = field("donor",actions,i)
            v = torch.lerp(a.float(),b.float(),fraction).to(a.dtype)
        actions = actions - (1.0/steps)*v
    return actions


def physical(values,stats):
    units=values[0,:,:7].float().cpu().numpy()
    units=np.clip(units,-1,1)
    units[:,6]=np.where(units[:,6]<.5,0,1)
    low,high=np.asarray(stats["min"]),np.asarray(stats["max"])
    return np.where(stats.get("mask",np.ones_like(low,dtype=bool)),.5*(units+1)*(high-low)+low,units)


class Coupled:
    @torch.no_grad()
    def __init__(self,runtime,source):
        self.runtime=runtime
        self.weights=mix.PairedMemory(runtime,source)

    @torch.no_grad()
    def observations(self,current,seed):
        contexts={}
        try:
            for source in ("anchor","donor"):
                self.weights.set(source)
                contexts[source]=mix.native.memory(self.runtime,current,seed)
        finally:
            self.weights.set("anchor")
        return contexts

    @torch.no_grad()
    def sample(self,current,seed,observations,fraction):
        assert self.weights.mode=="anchor"
        active=self.runtime.model.action_model
        expert=active.native
        assert expert.action_horizon==8 and expert.config.action_dim==8 and expert.num_inference_timesteps==4
        ctx=observations["anchor"][0]
        which=ctx.device
        state=np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,1,-1)
        state=torch.from_numpy(state).to(device=which)
        traces={"anchor":[],"donor":[]}

        def field(source,chunk,i):
            self.weights.set(source)
            timestep=int((1.0-i/float(expert.num_inference_timesteps))*expert.num_timestep_buckets)
            value=velocity(active,observations[source],state,chunk,timestep)
            traces[source].extend(active.routing_trace)
            return value

        try:
            with torch.random.fork_rng(devices=[which]),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
                torch.manual_seed(seed+1)
                torch.cuda.manual_seed_all(seed+1)
                noise=torch.randn((ctx.shape[0],expert.config.action_horizon,expert.config.action_dim),
                                  dtype=ctx.dtype,device=which)
                values=integrate(noise,expert.num_inference_timesteps,field,fraction)
        finally:
            self.weights.set("anchor")
        assert len(traces["anchor"])==(0 if fraction==1. else 32)
        assert len(traces["donor"])==(0 if fraction==0. else 32)
        active.routing_trace=traces["anchor"] or traces["donor"]
        assert active._memories is None and torch.isfinite(values).all()
        return values

    def action(self,current,seed,fraction):
        return physical(self.sample(current,seed,self.observations(current,seed),fraction),self.runtime.adapter.stats)
