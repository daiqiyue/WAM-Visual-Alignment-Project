"""Same original native action policy; persist first RGB before strict guard."""
import json,hashlib
from pathlib import Path
import numpy as np
from v33.common import write,sha,now
from v34.evaluate_repair import Policy as OriginalPolicy
from .common import TRAIN


def ah(value):return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


class Policy(OriginalPolicy):
    def action(self,current,seed):
        if self.calls==0 and self.dest is not None and not getattr(self,'ipc_preflight_active',False):
            sim=np.load(self.dest/'initial_sim_state.npy',allow_pickle=False)
            actual=dict(image_sha256=ah(current.image),wrist_sha256=ah(current.wrist_image),proprio_sha256=ah(current.proprio),
                instruction=current.instruction,post_warmup_simulator_state_sha256=ah(sim))
            protocol=json.loads((TRAIN/'evaluation_protocol.json').read_text())
            case=next(c for c in protocol['cases'] if c['case_id']==self.case_id)
            assert sha(case['canonical_start_reference'])==case['canonical_reference_sha256']
            expected=json.loads(Path(case['canonical_start_reference']).read_text())
            np.savez_compressed(self.dest/'first_current_before_guard.npz',image=current.image,
                wrist_image=current.wrist_image,proprio=current.proprio,instruction=np.array(current.instruction))
            write(self.dest/'first_current_before_guard.json',dict(utc=now(),actual=actual,expected=expected,
                field_exact={k:actual[k]==v for k,v in expected.items()},original_guard_unchanged=True))
        return super().action(current,seed)
