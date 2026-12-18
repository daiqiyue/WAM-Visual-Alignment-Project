"""Extend the archived physical replay by enabling only a vertical action component."""
import random

import numpy as np

from original_release import GAIN, INSERT, LIMIT, VELOCITY


def play(factory, record, receipts, initial, tape, arm):
    import torch
    from expanded_plus.environment import official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP, digest_array
    from v149_background_contact_replay.replay import Trace

    case=record["case"]
    seed=case["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env=factory(bddl_file_name=case["virtual_bddl"],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    try:
        original_noise=env.noise
        assert original_noise==case["expected_noise_code"]
        env.noise=0
        env.seed(seed)
        env.reset()
        env.set_init_state(official_state(case))
        for _ in range(10):
            env.step(WARMUP)
        warmed=env.get_sim_state()
        np.testing.assert_array_equal(warmed,initial)
        assert digest_array(warmed)==receipts["first"]["post_warmup_simulator_state_sha256"]
        track=Trace(env)
        track.record(env,None)
        needle=record["goal"]
        predicate=track.goals.index(needle)
        body=track.names.index(track.subject_bodies[needle[1]])
        obj,receiver=(env.env.object_states_dict[name] for name in needle[1:])
        opening=record["known_open_step"]-1
        assert np.all(tape[opening-3:opening,6]>0) and tape[opening,6]<0
        executed=[]
        insertion=[]
        before=None
        after=None
        stop_reason="source_exhausted"

        def snapshot():
            delta=np.asarray(receiver.get_geom_state()["pos"])-np.asarray(obj.get_geom_state()["pos"])
            assert delta.shape==(3,) and np.isfinite(delta).all()
            return dict(step=len(executed),xy_cm=float(100*np.linalg.norm(delta[:2])),
                        delta_cm=(100*delta).tolist(),bilateral=bool(track.samples[-1][1][body]==3),
                        predicates=track.samples[-1][3])

        def step(action):
            nonlocal stop_reason
            assert len(executed)<LIMIT
            executed.append(action.copy())
            _,_,done,_=env.step(action.tolist())
            track.record(env,bool(action[6]>0))
            if done or env.check_success():
                stop_reason="success"
                return True
            if len(executed)==LIMIT:
                stop_reason="step_limit"
                return True
            return False

        for i, source in enumerate(tape):
            if i==opening:
                assert len(executed)==opening and all(s[0] and s[1][body]==3 for s in track.samples[-3:])
                start=snapshot()
                before=dict(start=start,
                            state_sha=digest_array(env.get_sim_state()),
                            actions_sha=digest_array(np.asarray(executed)))
                if arm!="original_tape":
                    lost=False
                    for _ in range(INSERT):
                        delta=np.asarray(snapshot()["delta_cm"])/100
                        lost=lost or all(s[1][body]!=3 for s in track.samples[-2:])
                        move=np.zeros(7,dtype=tape.dtype)
                        move[6]=tape[opening-1,6]
                        if arm in ("horizontal_center","xyz_lower") and not lost:
                            command=GAIN*delta[:2]
                            move[:2]=command*min(1, VELOCITY/max(np.linalg.norm(command),1e-10))
                            if arm=="xyz_lower":
                                horizontal_squared=float(np.dot(move[:2],move[:2]))
                                z_budget=min(.2,max(0,VELOCITY**2-horizontal_squared)**.5)
                                move[2]=np.clip(GAIN*(delta[2]+.01),-z_budget,0)
                        halted=step(move)
                        insertion.append(dict(snapshot(),command=move.tolist(),lost=lost))
                        if halted:
                            break
                    if halted:
                        break
                after=snapshot()
            if step(source):
                break
        assert before is not None
        actions=np.asarray(executed)
        assert np.array_equal(actions[:opening],tape[:opening])
        if arm=="original_tape":
            np.testing.assert_array_equal(actions,tape)
            assert bool(env.check_success())==bool(receipts["success"])
        start_goals=np.asarray(track.samples[opening][3],dtype=bool)
        final=np.asarray(track.samples[-1][3],dtype=bool)
        opened=opening+(INSERT if arm!="original_tape" else 0)
        stable=None
        if len(executed)>=opened+24:
            interval=track.samples[opened+17:opened+25]
            assert len(interval)==8
            stable=all(s[1][body]==0 and s[3][predicate] for s in interval)
        return dict(prefix=before,release=after,insertions=insertion,steps=len(executed),
                    detached_on_17_through_24=stable,
                    commands_sha256=digest_array(actions),target_ever=any(s[3][predicate] for s in track.samples),
                    target_terminal=bool(final[predicate]),success=bool(env.check_success()),reason=stop_reason,
                    earlier_true_goals_lost=[goal for j,goal in enumerate(track.goals) if start_goals[j] and not final[j]],
                    terminal=[dict(goal_key=goal,satisfied=bool(final[j])) for j,goal in enumerate(track.goals)])
    finally:
        env.close()

