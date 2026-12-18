"""Future queries inside the published action DiT; no teacher input interface."""
import torch
from torch import nn


class FutureQueries(nn.Module):
    def __init__(self,head):
        super().__init__()
        assert head.config.add_pos_embed
        assert head.model.config.positional_embeddings is None
        self.embedding=nn.Parameter(torch.empty(8,head.input_embedding_dim,device='cuda'))
        nn.init.trunc_normal_(self.embedding,std=.02)
        self.register_buffer('action_positions',torch.tensor([1,1,3,3,5,5,7,7],device='cuda'),persistent=False)
        self.enabled=True;self.latest=None;self.metadata={}
        # Do not register head as a child: it already belongs to the WAM.
        def before(module,args,kwargs):
            if not self.enabled:return
            original=kwargs['hidden_states']
            q=self.embedding.to(original.dtype)+head.position_embedding(self.action_positions)
            extended=torch.cat([q[None].expand(original.shape[0],-1,-1),original],dim=1)
            assert torch.equal(extended[:,8:],original),'Original action/state tokens moved or changed'
            kwargs['hidden_states']=extended
            self.metadata={'original_length':original.shape[1],'extended_length':extended.shape[1],
                           'query_positions':self.action_positions.tolist(),'original_action_positions':list(range(8)),
                           'query_order':'future_time_major, external then wrist','future_RGB_offsets':[2,4,6,8],
                           'mapping_rule':'observation t+2j follows action index 2j-1',
                           'mask':'existing bidirectional self-attention, no added mask',
                           'teacher_is_input':False}
            return args,kwargs
        def after(module,args,output):self.latest=output[:,:8] if self.enabled else None
        self._pre_handle=head.model.register_forward_pre_hook(before,with_kwargs=True)
        self._post_handle=head.model.register_forward_hook(after)


def install_queries(runtime,supervision=True):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(300+runtime.seed);torch.cuda.manual_seed(300+runtime.seed)
        runtime.model.robust_queries=FutureQueries(runtime.model.action_model)
        if supervision:
            runtime.model.robust_alignment_head=nn.Linear(runtime.model.action_model.model.config.output_dim,768).cuda()
    return runtime.model.robust_queries
