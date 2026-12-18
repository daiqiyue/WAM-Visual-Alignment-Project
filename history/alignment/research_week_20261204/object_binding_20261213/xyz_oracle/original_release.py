"""Counterfactual lateral correction at original openings after a retained grasp."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

HOME = Path("/path/to/reports")
RETENTION = HOME/"cosmos_feedback_forecast_dec07/carry_retention_verified.json"
OLD = HOME/"cosmos_wrist_guard_dec07"
SCORE = OLD/"fresh_three_arm_results.json"
BUNDLE = OLD/"fresh_shared_archive_receipt.json"
RESERVATION = Path.cwd()/"alignment/research_week_20261204/wrist_repair_guard/fresh_reservation.json"
ARMS = ("original_tape","matched_pause","horizontal_center")
IMAGE = "current_image_guarded_router"
INSERT = 12
LIMIT = 520
VELOCITY = .4
GAIN = 5


def sha(raw):
    return sha256(raw).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        h = sha256()
        for s in iter(lambda:f.read(4<<20),b""):
            h.update(s)
        return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)


def freeze(path):
    trace = read(RETENTION)
    assert trace["new_scored_rollouts"] == trace["training_inputs"] == 0
    scores = {row["case"]:row for row in read(SCORE)["cases"]}
    assert len(scores)==312
    cases = {row["case_id"]:row for row in read(RESERVATION)["records"]}
    assert cases.keys()==scores.keys()
    retained=[]
    for row in trace["records"]:
        cid=row["case"]
        category=row["category"]
        assert category==scores[cid]["category"] and not scores[cid]["results"][IMAGE]
        for goal in row["goals"]:
            observed=row["retention"][goal[1]]
            if observed["stage"] != "bilateral_hold_until_commanded_open":
                continue
            assert len(goal)==3 and goal[0] in ("on","in")
            begin,end=observed["moving_hold_intervals"][-1]
            assert end==observed["first_open_after_moving_hold"] and end-begin>=3
            retained.append(dict(id=cid,category=category,goal=goal,known_open_step=end,
                                 interval=[begin,end],case=cases[cid],
                                 archive_arm="native" if scores[cid]["native_reused"] else IMAGE,
                                 development_only=True))
    assert len(retained)==len({r["id"] for r in retained})==12
    retained.sort(key=lambda x:(x["goal"],x["id"]))
    files=[Path(__file__),SCORE,BUNDLE,RESERVATION,RETENTION,
           HOME/"cosmos_feedback_forecast_dec07/retention_lock.json",
           Path("alignment/vendor/LIBERO-plus/libero/libero/envs/object_states/base_object_states.py"),
           Path("alignment/v149_background_contact_replay/replay.py"),
           Path("alignment/expanded_plus/environment.py")]
    head={str(k):file_hash(k) for k in files}
    archive=read(BUNDLE)
    assert archive["scored_cases"]==312
    master=Path(archive["shared_archive"])
    assert file_hash(master)==archive["sha256"]
    with ZipFile(master) as z:
        master_hashes=json.loads(z.read("sha256.json"))
        for case in retained:
            member=f"{case['id']}/{case['archive_arm']}.zip"
            assert sha(z.read(member))==master_hashes[member]
            case.update(member=member, member_sha256=master_hashes[member])
    smoke=[next(x for x in retained if x["goal"][1]==target) for target in
           ("black_book_1","chocolate_pudding_1","porcelain_mug_1")]
    remaining=[x for x in retained if x["id"] not in {r["id"] for r in smoke}]
    slots=[smoke]+[remaining[i::3] for i in range(3)]
    write(path,dict(archive=str(master),archive_sha256=archive["sha256"],sources=head,slots=slots,arms=ARMS,
                    fixed=dict(action_limit=LIMIT,insert=INSERT,command_xy_norm=VELOCITY,gain=GAIN,
                               min_sustained=3),
                    scope="all already exposed primary failures where a moving bilateral hold lasted until first original opening after that hold",
                    new_policy_scores=0,plus_training_inputs=0,protected_cases_read=0))
    print("Frozen",[(len(s),[e["id"] for e in s]) for s in slots])
    print("Distinct raw physical starts",len({x["case"]["raw_float64_sha256"] for x in retained}))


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
                        delta=np.asarray(snapshot()["delta_cm"][:2])/100
                        lost=lost or all(s[1][body]!=3 for s in track.samples[-2:])
                        move=np.zeros(7,dtype=tape.dtype)
                        move[6]=tape[opening-1,6]
                        if arm=="horizontal_center" and not lost:
                            command=GAIN*delta
                            move[:2]=command*min(1, VELOCITY/max(np.linalg.norm(command),1e-10))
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
        return dict(prefix=before,release=after,insertions=insertion,steps=len(executed),
                    commands_sha256=digest_array(actions),target_ever=any(s[3][predicate] for s in track.samples),
                    target_terminal=bool(final[predicate]),success=bool(env.check_success()),reason=stop_reason,
                    earlier_true_goals_lost=[goal for j,goal in enumerate(track.goals) if start_goals[j] and not final[j]],
                    terminal=[dict(goal_key=goal,satisfied=bool(final[j])) for j,goal in enumerate(track.goals)])
    finally:
        env.close()


def run(plan_path, slot, out):
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging
    import torch
    plan=read(plan_path)
    assert plan["new_policy_scores"]==plan["plus_training_inputs"]==plan["protected_cases_read"]==0
    assert tuple(plan["arms"])==ARMS
    assert torch.cuda.is_available() is False and os.environ["MUJOCO_GL"]=="disable"
    assert os.environ["SLURM_JOB_ID"]
    for name,expect in plan["sources"].items():
        p=Path(__file__) if Path(name).name=="release.py" else Path(name)
        assert file_hash(p)==expect,p
    os.environ["LIBERO_CONFIG_PATH"]=str(CONFIG)
    sys.path.insert(0,str(VENDOR))
    torch.set_num_threads(1)
    rows=[]
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR","/tmp")) as tmp, ZipFile(plan["archive"]) as zipdata:
        prepare_simulator_logging(Path(tmp)/"simulator")
        from libero.libero.envs import env_wrapper
        for item in plan["slots"][slot]:
            package=zipdata.read(item["member"])
            assert sha(package)==item["member_sha256"]
            with ZipFile(BytesIO(package)) as f:
                raw=f.read("verified.json")
                stamp=json.loads(f.read("arm.json"))
                original=json.loads(raw)
                assert stamp["record_sha256"]==sha(raw)
                assert original["case"]==item["id"] and original["condition"]==item["archive_arm"] and not original["success"]
                values={}
                for name in ("actions.npy","initial_sim_state.npy"):
                    data=f.read(name)
                    assert sha(data)==original["assets"][name]
                    values[name]=np.load(BytesIO(data),allow_pickle=False)
            tape=values["actions.npy"]
            assert tape.shape==(original["steps"],7)
            found={a:play(env_wrapper.ControlEnv,item,original,values["initial_sim_state.npy"],tape,a) for a in ARMS}
            assert len({a["prefix"]["state_sha"] for a in found.values()})==1
            assert len({a["prefix"]["actions_sha"] for a in found.values()})==1
            assert not found[ARMS[0]]["target_terminal"] and not found[ARMS[0]]["success"]
            rows.append(dict(case=item["id"],category=item["category"],goal=item["goal"],
                             raw_start=item["case"]["raw_float64_sha256"],arms=found))
            print("Verified archived and controls",item["id"],item["goal"],
                  {a:(x["target_terminal"],x["success"]) for a,x in found.items()},flush=True)
    write(out,dict(slot=slot,job=os.environ["SLURM_JOB_ID"],rows=rows,lock=file_hash(plan_path),
                   plus_training_inputs=0,protected_cases_read=0,new_policy_scores=0))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("freeze","run"))
    p.add_argument("plan",type=Path)
    p.add_argument("--slot",type=int)
    p.add_argument("--out",type=Path)
    options=p.parse_args()
    if options.mode=="freeze":
        freeze(options.plan)
    else:
        run(options.plan,options.slot,options.out)
