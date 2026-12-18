"""Persist actual first inputs before the unmodified canonical trial guard."""
import hashlib
import json
from pathlib import Path

import numpy as np

from v33.common import ROOT,write,sha,now
from v34.evaluate_repair import Policy as OriginalPolicy

PROTOCOL=ROOT/'alignment/v93_parallel_predictive_main/evaluation_protocol.json'


def array_sha(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


class Policy(OriginalPolicy):
    def action(self,current,seed):
        if self.calls==0 and self.dest is not None and not getattr(self,'ipc_preflight_active',False):
            sim=np.load(self.dest/'initial_sim_state.npy',allow_pickle=False)
            actual=dict(image_sha256=array_sha(current.image),wrist_sha256=array_sha(current.wrist_image),
                proprio_sha256=array_sha(current.proprio),instruction=current.instruction,
                post_warmup_simulator_state_sha256=array_sha(sim))
            p=json.loads(PROTOCOL.read_text())
            case=next(c for c in p['cases'] if c['case_id']==self.case_id)
            assert sha(case['canonical_start_reference'])==case['canonical_reference_sha256']
            expected=json.loads(Path(case['canonical_start_reference']).read_text())
            np.savez_compressed(self.dest/'first_current_before_guard.npz',image=current.image,
                wrist_image=current.wrist_image,proprio=current.proprio,instruction=np.array(current.instruction))
            write(self.dest/'first_current_before_guard.json',dict(utc=now(),actual=actual,expected=expected,
                field_exact={k:actual[k]==expected[k] for k in expected},original_guard_unchanged=True))
        return super().action(current,seed)
