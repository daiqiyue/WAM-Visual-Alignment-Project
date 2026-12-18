"""Reproduce the physical path of the one extreme exposure outlier."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from fit import HERE,PROJECT,digest,read,write


def main():
    import torch
    from expanded_plus.protocol import CONFIG,VENDOR
    from research_week_20261204.clean_appearance_router import official_failure_replay
    from simulator_logging import prepare_simulator_logging
    from v149_background_contact_replay import replay as physical

    assert os.environ.get("SLURM_JOB_ID")
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.environ["MUJOCO_GL"]=="disable"
    torch.set_num_threads(1)
    background=read(HERE/"prefix_verified.json")["rows"]
    controls=read(PROJECT/"preclosure_reobserve/development_lock.json")
    largest,cid,snapshot=max((e["xy_motion_cm"],cid,e) for cid,r in background.items()
                             if r["category"]=="Background Textures" for e in r["rows"])
    distorted=controls["cases"][cid]
    matched=controls["cases"][distorted["case"]["clean_pair"]]
    assert distorted["case"]["raw_float64_sha256"]==matched["case"]["raw_float64_sha256"]
    role=snapshot["role"]
    os.environ["LIBERO_CONFIG_PATH"]=str(CONFIG)
    sys.path.insert(0,str(VENDOR))
    base=physical.Trace
    readbacks={}
    with TemporaryDirectory(dir="/tmp") as work:
        prepare_simulator_logging(work)
        from libero.libero.envs.env_wrapper import ControlEnv

        for category,item in (("background",distorted),("clean",matched)):
            for method in ("reference","native"):
                source=Path(item[method])
                assert digest(source)==controls["sources"][str(source)]
                receipt=read(source)
                paths=dict(receipt=source,actions=source.with_name("actions.npy"),
                           initial=source.with_name("initial_sim_state.npy"))
                assert all(digest(p)==receipt["assets"][p.name] for k,p in paths.items() if k!="receipt")
                evidence=[]

                class Probe(base):
                    def __init__(self,env):
                        super().__init__(env)
                        self.column=self.names.index(self.subject_bodies[role])
                    def record(self,env,close):
                        super().record(env,close)
                        data=env.sim.data
                        model=env.sim.model
                        targets=self.targets[self.column]
                        contact=set()
                        for i in range(data.ncon):
                            a,b=data.contact[i].geom1,data.contact[i].geom2
                            if a in targets and b not in targets:
                                contact.add(model.geom_id2name(b))
                            elif b in targets and a not in targets:
                                contact.add(model.geom_id2name(a))
                        pos=np.asarray(env.env.object_states_dict[role].get_geom_state()["pos"]).copy()
                        evidence.append(dict(target=pos.tolist(),body=self.samples[-1][2][self.column],
                                             contact_geoms=sorted(str(x) for x in contact),
                                             finger_contact=self.samples[-1][1][self.column],
                                             closed=bool(close)))
                with patch.object(physical,"Trace",Probe):
                    outcome=official_failure_replay.replay(item["case"],paths,ControlEnv)
                xyz=np.asarray([r["target"] for r in evidence])
                displacement=100*np.linalg.norm(xyz[:,:2]-xyz[0,:2],axis=1)
                tick=snapshot["tick"]
                first=np.flatnonzero(displacement>=1.)
                near=int(first[0]) if len(first) else None
                if (category,method)==("background","reference"):
                    assert abs(displacement[tick]-largest)<1e-7
                    np.testing.assert_allclose(xyz[tick],snapshot["truth"],rtol=0,atol=1e-8)
                readbacks[f"{category}_{method}"]=dict(case=item["case"]["case_id"],target=role,
                     original_complete=bool(outcome["outcome"]),steps=outcome["steps"],recorded_check=tick,
                     first_motion_above_1cm=near,xy_cm_at_check=float(displacement[tick]) if len(xyz)>tick else None,
                     xyz_at_check=xyz[tick].tolist() if len(xyz)>tick else None,
                     trace_prefix=evidence[:min(65,len(evidence))],original_action_sha=receipt["assets"]["actions.npy"])
                print(category,method,near,readbacks[f"{category}_{method}"]["xy_cm_at_check"],flush=True)
    write(HERE/"outlier_verified.json",dict(case=cid,role=role,tick=snapshot["tick"],largest_background_motion_cm=largest,
          verified_prefix=digest(HERE/"prefix_verified.json"),rollouts=readbacks,new_policy_rollouts=0,
          plus_training_inputs=0,protected_cases_read=0))


if __name__=="__main__":
    main()
