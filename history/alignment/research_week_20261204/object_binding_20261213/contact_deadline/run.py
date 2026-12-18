"""Compare nominal and live receiver positions using the same release clock."""
from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "xyz_oracle"))
from run import EXPOSED_ARCHIVE, TARGET, digest, filehash


LABELS = HERE.parents[1] / "placement_settle/late_labels_7574534"
REPOSITORY = HERE.parents[3]
TASKS = {4: 0, 6: 1}
ARM = "current_image_guarded_router"
CONDITIONS = ("original", "clean_goal", "live_goal")
LIMIT = 520
LOOKAHEAD = 12
GAIN = 5.0
CORRECTION_CAP = .4
JOBS = 16


def read(path):
    return json.loads(Path(path).read_bytes())


def write_new(path, value):
    with Path(path).open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)


def lock_plan(out):
    prior_lock = read(HERE.parent / "xyz_oracle/original_locked.json")
    upstream = {Path(name).name: (Path(name), expected) for name, expected in prior_lock["sources"].items()}
    manifest, expected_manifest = upstream["fresh_reservation.json"]
    score, expected_score = upstream["fresh_three_arm_results.json"]
    assert filehash(manifest) == expected_manifest and filehash(score) == expected_score
    assert filehash(EXPOSED_ARCHIVE) == prior_lock["archive_sha256"]
    scope = {r["case_id"]: r for r in read(manifest)["records"] if r["task_index"] in TASKS}
    published = {r["case"]: r for r in read(score)["cases"] if r["task"] in TASKS}
    assert set(scope) == set(published) and len(scope) == 64
    assert set(Counter(row["category"] for row in scope.values()).values()) == {8}
    counts = Counter()
    items = []
    with ZipFile(EXPOSED_ARCHIVE) as outer:
        archive_hashes = json.loads(outer.read("sha256.json"))
        for cid, case in sorted(scope.items()):
            row = published[cid]
            method = "native" if row["native_reused"] else ARM
            member = f"{cid}/{method}.zip"
            assert Path(row["archive_sources"][method]).name == f"{method}.zip"
            assert row["results"][method] == row["results"][ARM]
            counts[method] += 1
            items.append(dict(case=case, ref_success=row["results"][ARM], archived_method=method,
                              member=member, member_sha256=archive_hashes[member]))
    assert counts == {ARM: 39, "native": 25}

    clean_mapping = REPOSITORY / "alignment/v318_original_grasp_events/plan.json"
    clean_plan = read(clean_mapping)
    assert clean_plan["original_clean_only"]
    receipts = read(LABELS / "verified.json")
    targets = {}
    for task, clean_task in TASKS.items():
        data = LABELS / f"task_{clean_task}/labels.json"
        assert filehash(data) == receipts["assets"][str(data)]
        expected_task, = {r["task"] for r in scope.values() if r["task_index"] == task}
        spec = clean_plan["tasks"][str(clean_task)]
        assert Path(spec["bddl"]).stem == expected_task
        training = {e["episode"] for e in spec["records"] if e["split"] == "train"}
        rows = [r for r in read(data)["rows"] if r["goal"] == TARGET and r["lead"] == 0]
        assert len({r["episode"] for r in rows}) == len(rows) == 21
        assert {r["episode"] for r in rows} <= training
        plate = np.asarray([r["receiver"] for r in rows])
        bank_path = LABELS.parent / "bank_7574216/medians.json"
        bank = read(bank_path)[str(clean_task)]["/".join(TARGET)]
        assert bank["supported"] and bank["n"] >= 5
        targets[task] = dict(source=str(data), sha256=filehash(data), task_map_source=str(clean_mapping),
                             task_map_sha256=filehash(clean_mapping), n=len(rows),
                             plate=np.median(plate,axis=0).tolist(), mug_offset=bank["median_xyz"],
                             offset_source=str(bank_path), offset_sha256=filehash(bank_path))
    lock = dict(archive_sha256=prior_lock["archive_sha256"],
                old_manifest_sha256=expected_manifest, old_scores_sha256=expected_score,
                protocol_sha256=filehash(HERE/"protocol.md"), code_sha256=filehash(__file__),
                batch_sha256=filehash(HERE/"replay.sbatch"),
                all_starts=len(items), scopes=dict(primary=48, clean=8,language=8),
                cases=[items[i::JOBS] for i in range(JOBS)], arms=CONDITIONS, targets=targets,
                plus_training_inputs=0, protected_cases_read=0, learned_policy_scores=0)
    write_new(out, lock)
    print("Locked case count and source tapes",len(items),dict(counts))


def load_source(archive, item):
    package = archive.read(item["member"])
    assert digest(package) == item["member_sha256"]
    with ZipFile(BytesIO(package)) as z:
        receipt_bytes = z.read("verified.json")
        assert digest(receipt_bytes) == json.loads(z.read("arm.json"))["record_sha256"]
        receipt = json.loads(receipt_bytes)
        assert receipt["case"] == item["case"]["case_id"] and receipt["condition"] == item["archived_method"]
        assert receipt["success"] == item["ref_success"]
        arrays = []
        for filename in ("initial_sim_state.npy","actions.npy"):
            data = z.read(filename)
            assert digest(data) == receipt["assets"][filename]
            arrays.append(np.load(BytesIO(data),allow_pickle=False))
    initial,tape = arrays
    assert tape.shape == (receipt["steps"],7) and len(tape) <= LIMIT
    assert np.isfinite(tape).all()
    return receipt,initial,tape


def next_opening(tape):
    """Find the next pre-recorded open command at each closed command."""
    found = np.full(len(tape), -1, dtype=int)
    release = -1
    for i in reversed(range(len(tape))):
        if tape[i,6] < 0:
            release = i
        if tape[i,6] > 0:
            found[i] = release
    return found


def replay(factory, case, receipt, initial, tape, target, arm, expected_opportunity=None):
    import torch
    from expanded_plus.environment import official_state
    from evaluation_exposure.smoke_layout_reset import WARMUP, digest_array
    from v149_background_contact_replay.replay import Trace

    seed = case["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = factory(bddl_file_name=case["virtual_bddl"],has_renderer=False,
                  has_offscreen_renderer=False,use_camera_obs=False)
    try:
        assert env.noise == case["expected_noise_code"]
        env.noise = 0
        env.seed(seed)
        env.reset()
        env.set_init_state(official_state(case))
        for _ in range(10):
            env.step(WARMUP)
        warmed = env.get_sim_state()
        np.testing.assert_array_equal(warmed, initial)
        assert digest_array(warmed) == receipt["first"]["post_warmup_simulator_state_sha256"]
        trace = Trace(env)
        trace.record(env,None)
        goal_present = TARGET in trace.goals
        predicate = trace.goals.index(TARGET) if goal_present else None
        body = trace.names.index(trace.subject_bodies[TARGET[1]]) if goal_present else None
        if goal_present:
            mug,plate = (env.env.object_states_dict[name] for name in TARGET[1:])
        nominal = np.asarray(target["plate"][:2])
        offset = np.asarray(target["mug_offset"][:2])
        scheduled = next_opening(tape)
        actions = []
        opportunity = None
        observed_open = None
        correction_rows = []
        lost_contact = False
        stop_reason = "source_exhausted"

        def snapshot(i):
            cup_xyz = np.asarray(mug.get_geom_state()["pos"])
            plate_xyz = np.asarray(plate.get_geom_state()["pos"])
            return dict(step=i,mug=cup_xyz.tolist(),plate=plate_xyz.tolist(),
                        true_error_cm=float(100*np.linalg.norm(plate_xyz[:2]+offset-cup_xyz[:2])),
                        contact=trace.samples[-1][1][body],goal=trace.samples[-1][3][predicate])

        for i,source in enumerate(tape):
            action = source.copy()
            remaining = scheduled[i]-i
            if goal_present and opportunity is None and 0 < remaining <= LOOKAHEAD and len(trace.samples)>=3:
                if all(s[0] is True and s[1][body]==3 for s in trace.samples[-3:]):
                    opportunity = dict(trigger=i,opening=int(scheduled[i]),
                                       state_sha256=digest_array(env.get_sim_state()),
                                       action_prefix_sha256=digest_array(np.asarray(actions)),
                                       observation=snapshot(i))
                    if arm != "original":
                        assert opportunity == expected_opportunity
            if opportunity is not None:
                opening = opportunity["opening"]
                if i == opening:
                    assert source[6] < 0
                    observed_open = snapshot(i)
                elif i < opening and arm != "original":
                    assert source[6] > 0
                    lost_contact = lost_contact or all(s[1][body] != 3 for s in trace.samples[-2:])
                    if not lost_contact:
                        current = snapshot(i)
                        receiver = np.asarray(current["plate"][:2]) if arm == "live_goal" else nominal
                        correction = GAIN*(receiver+offset-np.asarray(current["mug"][:2]))
                        correction *= min(1, CORRECTION_CAP/max(float(np.linalg.norm(correction)),1e-10))
                        action[:2] = np.clip(source[:2]+correction,-1,1)
                        correction_rows.append(dict(observation=current, requested=correction.tolist(),
                                                    old_xy=source[:2].tolist(),new_xy=action[:2].tolist()))
            actions.append(action)
            _,_,done,_ = env.step(action.tolist())
            trace.record(env,bool(action[6]>0))
            if done or env.check_success():
                stop_reason = "success" if env.check_success() else "environment_done"
                break
        used = np.asarray(actions)
        success = bool(env.check_success())
        if arm == "original":
            np.testing.assert_array_equal(used,tape)
            assert success == receipt["success"]
        else:
            assert opportunity == expected_opportunity
            np.testing.assert_array_equal(used[:,2:],tape[:len(used),2:])
            np.testing.assert_array_equal(used[:opportunity["trigger"]],tape[:opportunity["trigger"]])
            np.testing.assert_array_equal(used[opportunity["opening"]:],tape[opportunity["opening"]:len(used)])
        stable = None
        if observed_open is not None and len(actions) >= opportunity["opening"]+24:
            begin = opportunity["opening"]
            sample = trace.samples[begin+17:begin+25]
            assert len(sample) == 8
            stable = all(s[1][body] == 0 and s[3][predicate] for s in sample)
        return dict(opportunity=opportunity,goal_present=goal_present,at_open=observed_open,
                    matched_open_window=opportunity is not None,stable_detached=stable,
                    target_terminal=trace.samples[-1][3][predicate] if goal_present else None,
                    success=success,steps=len(actions),reason=stop_reason,reused=False,
                    source_commands_available=len(tape), commands_sha256=digest_array(used),
                    changed_commands=int(np.any(used!=tape[:len(used)],axis=1).sum()),
                    correction=correction_rows,loss_contact_before_open=lost_contact)
    finally:
        env.close()


def run(plan, slot, out):
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging
    import torch

    assert Path(__file__).resolve()==HERE/"run.py"
    lock = read(plan)
    assert tuple(lock["arms"]) == CONDITIONS and lock["all_starts"] == 64
    assert lock["protocol_sha256"] == filehash(HERE/"protocol.md")
    assert lock["code_sha256"] == filehash(__file__)
    assert lock["batch_sha256"] == filehash(HERE/"replay.sbatch")
    assert lock["archive_sha256"] == filehash(EXPOSED_ARCHIVE)
    assert os.environ["SLURM_JOB_ID"] and os.environ["MUJOCO_GL"]=="disable" and not torch.cuda.is_available()
    assert not torch.cuda.is_initialized()
    os.environ["LIBERO_CONFIG_PATH"] = str(CONFIG)
    sys.path.insert(0,str(VENDOR))
    torch.set_num_threads(1)
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR","/tmp")) as tmp, ZipFile(EXPOSED_ARCHIVE) as archive:
        prepare_simulator_logging(Path(tmp)/"simulator")
        from libero.libero.envs import env_wrapper

        rows = []
        for item in lock["cases"][slot]:
            case = item["case"]
            cid = case["case_id"]
            print("START",cid,item["archived_method"],flush=True)
            source,initial,actions = load_source(archive,item)
            values = (env_wrapper.ControlEnv,case,source,initial,actions,lock["targets"][str(case["task_index"])])
            base = replay(*values,"original")
            arms = {"original":base}
            for arm in CONDITIONS[1:]:
                arms[arm] = (dict(base,reused=True) if base["opportunity"] is None
                             else replay(*values,arm,base["opportunity"]))
            for arm,result in arms.items():
                print(cid,arm,result["success"],result["target_terminal"],result["stable_detached"],
                      result["changed_commands"], result["steps"],flush=True)
            rows.append(dict(case=cid,raw_start=case["raw_float64_sha256"],task=case["task_index"],
                             category=case["category"],archive=item["member"],arms=arms))
    write_new(out,dict(slot=slot,lock=filehash(plan),job=os.environ["SLURM_JOB_ID"],rows=rows))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--freeze",type=Path)
    parser.add_argument("--plan",type=Path)
    parser.add_argument("--slot",type=int)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.freeze:
        lock_plan(args.freeze)
    else:
        run(args.plan,args.slot,args.out)
