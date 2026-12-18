"""Learn the original expert's release waypoint from its preceding clean observations."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from v33.common import ROOT, allocation, digest, now, sha, write
from v128_clean_motion_prior.retrieval import motion, pose, read_episode
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import predict, ridge, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as encoder
from v259_gallery_attention import probe as source


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
LABELS = BASE / "clean_targets.json"
LEADS = (8, 24)
ARMS = ("clock", "proprio", "native", "native_reordered", "dinov2", "dinov2_reordered")
PENALTY = .7


def target(state, settle):
    return Rotation.from_rotvec(state[3:6]).inv().apply(settle[:3] - state[:3])


def grid_permutation(window):
    return np.random.default_rng(276000 + 1024 * window["episode_index"] + window["frame"]).permutation(4)


def example(ep, task, split, frame, release, states):
    current, past = states[frame], states[frame-8]
    xyz = target(current, states[release])
    return dict(window=dict(episode_index=ep, frame=frame, task_index=task, split=split),
                release=release, lead=release-frame, target_m=xyz.tolist(), current=current.tolist(), past=past.tolist())


def get_windows(episode, split, states, actions, releases):
    rows = []
    for release in releases(states, actions):
        for lead in LEADS:
            t = release-lead
            if t < 8:
                continue
            row = example(episode["episode_index"], episode["task_index"], split, t, release, states)
            assert actions[t, 6] == 0 and actions[release, 6] == 1
            if np.linalg.norm(row["target_m"]) >= .015:
                rows.append(row)
    assert len({r["window"]["frame"] for r in rows}) == len(rows)
    return rows


def fixture():
    from v161_clean_placement_tracks.mine import releases

    states = np.zeros((70, 8), dtype=np.float32)
    actions = np.ones((70, 7), dtype=np.float32)
    actions[4:42, 6] = 0
    states[42, :3] = [.08, 0, 0]
    states[60, :3] = [.04, 0, 0]
    states[18, 5] = np.pi/2
    test = get_windows(dict(episode_index=1, task_index=4), "train", states, actions, releases)
    assert [r["window"]["frame"] for r in test] == [34, 18]
    np.testing.assert_allclose(test[1]["target_m"], [0, -.08, 0], rtol=0, atol=1e-7)
    np.testing.assert_array_equal(np.sort(grid_permutation(test[0]["window"])), np.arange(4))
    assert "release" not in parts(test[0])


def freeze():
    from v161_clean_placement_tracks import mine

    fixture()
    assert not PLAN.exists() and not LABELS.exists()
    checkpoint = source.checked()
    fs = [Path(__file__), Path(mine.__file__), BASE / "LABEL_CPU.sbatch", BASE / "READOUT_GPU.sbatch",
          BASE / "AUDIT_CPU.sbatch", ROOT / "dataset_split_v3.json", source.PLAN]
    plan = dict(utc=now(), raw_clean_only=True, teacher_only_target=True, source_checkpoint=checkpoint["source_checkpoint"],
                checkpoint_plan=checkpoint["checkpoint_plan"], leads=LEADS, arms=ARMS, penalty=PENALTY,
                eligibility="original sustained release with 24 closed steps, 18 open steps and 2.5cm retreat; target motion >=1.5cm",
                target="expert gripper centre at release in current gripper frame, not an estimated object position",
                query="current original observations, calibration-frame index and proprio from previous 8 steps; lead is used only to report heldout strata",
                measure="episode-macro Euclidean mm and direction cosine on fixed heldout windows",
                decision="visual predictor improves versus proprio and own spatial-shuffle control by paired episode interval",
                source_sha256={str(f): sha(f) for f in fs})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print(plan["identity_sha256"], flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["raw_clean_only"] and p["teacher_only_target"] and all(sha(f) == h for f, h in p["source_sha256"].items())
    return p


def label():
    from v6.data import Windows
    from v161_clean_placement_tracks.mine import releases

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("SLURM_JOB_ID")
    p = checked()
    data = {split: Windows(split) for split in ("train", "validation")}
    all_episodes = [{e["episode_index"] for e in dataset.episodes} for dataset in data.values()]
    assert [len(ids) for ids in all_episodes] == [308, 71] and not all_episodes[0] & all_episodes[1]
    rows, sources = [], {}
    for split, api in data.items():
        for ep in api.episodes:
            f = api.root / f"data/chunk-000/episode_{ep['episode_index']:06d}.parquet"
            sources[str(f)] = sha(f)
            states, actions = read_episode(api, ep)
            rows.extend(get_windows(ep, split, states, actions, releases))
        print("ORIGINAL_RELEASE_WINDOWS", split, sum(r["window"]["split"] == split for r in rows), flush=True)
    assert not LABELS.exists()
    write(LABELS, dict(utc=now(), status="completed", plan=p["identity_sha256"], rows=rows, parquet_sha256=sources,
                       original_clean_only=True, update_count=0))


def parts(row):
    window = row["window"]
    now_state = np.asarray(row["current"], dtype=np.float32)[None]
    old_state = np.asarray(row["past"], dtype=np.float32)[None]
    tick = window["frame"]/520.0
    fixed = np.r_[np.eye(10)[window["task_index"]], tick, tick**2, tick**3]
    return dict(clock=fixed, proprio=np.r_[fixed, pose(now_state)[0], motion(now_state, old_state)[0]])


def features(rows, arm):
    if arm in ("clock", "proprio"):
        return np.stack([parts(r)[arm] for r in rows])
    name = arm.split("_")[0]
    data = []
    for row in rows:
        grid = np.asarray(row[name])
        assert grid.shape == (2, 4, 32)
        if arm.endswith("_reordered"):
            grid = grid[:, grid_permutation(row["window"])]
        data.append(np.r_[parts(row)["proprio"], grid.ravel()])
    return np.stack(data)


def extract():
    import torch
    from torch.nn.functional import layer_norm
    from transformers import Dinov2WithRegistersModel
    from v6.data import Windows
    from v66_arps.state import current_camera_tokens
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader
    from wrappers.models import CurrentObservation

    p = checked()
    source_labels = read(LABELS)
    assert p["identity_sha256"] == source_labels["plan"] and source_labels["original_clean_only"]
    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"GPU_{job}"
    out.mkdir()
    cp = p["source_checkpoint"]
    rt = screen.restore(out / "runtime", screen.checked())
    assert load(cp["receipt"], rt, read(p["checkpoint_plan"]))["step"] == 10000
    assert rt.teacher is None and fingerprint(rt.model) == cp["fingerprint"]
    rt.model.eval()
    dino, info = Dinov2WithRegistersModel.from_pretrained(str(encoder.DINO), local_files_only=True, output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
    dino.eval().requires_grad_(False).cuda()
    native_projection = torch.randn((2048, 32), generator=torch.Generator().manual_seed(27601)).cuda()/32**.5
    dino_projection = torch.randn((768, 64), generator=torch.Generator().manual_seed(24601)).cuda()/8
    teacher_projection = torch.randn((64, 32), generator=torch.Generator().manual_seed(27602)).cuda()/32**.5
    apis = {s: Windows(s) for s in ("train", "validation")}
    names = {e["episode_index"]: e for api in apis.values() for e in api.episodes}
    rows, verified = [], set()
    with torch.no_grad():
        for i, row in enumerate(source_labels["rows"]):
            w = row["window"]
            n, t, task = (w[k] for k in ("episode_index", "frame", "task_index"))
            ep = names[n]
            assert ep["task_index"] == task and ep["split"] == w["split"]
            table, image = apis[w["split"]].episode(n)
            obs = CurrentObservation(image["image"][t].copy(), image["wrist_image"][t].copy(),
                                     np.asarray(table.iloc[t]["observation.state"], dtype=np.float32).copy(), ep["instruction"])
            np.testing.assert_array_equal(obs.proprio, row["current"])
            seed = 276000 + 2000 * n + t
            hidden, meta = rt.action_conditioning_pass(obs, seed)
            assert meta["camera_order"] == ["external", "wrist"] and not meta["GT_future_in_condition"]
            memory = rt.memories(hidden, obs)[0]
            if task not in verified:
                assert_reader(rt, {"current": obs}, seed, memory)
                verified.add(task)
            native = layer_norm(current_camera_tokens(memory).float(), (2048,)) @ native_projection
            teacher = encoder.teacher_grid(dino, obs, dino_projection) @ teacher_projection
            def pool(field):
                return field.reshape(2, 2, 7, 2, 7, 32).mean(dim=(2, 4)).reshape(2, 4, 32).cpu().tolist()
            rows.append(dict(**row, native=pool(native), dinov2=pool(teacher)))
            if (i+1) % 80 == 0:
                print("ORIGINAL_RELEASE_FEATURES", i+1, flush=True)
    assert fingerprint(rt.model) == cp["fingerprint"] and len(rows) == len(source_labels["rows"])
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], labels=sha(LABELS), rows=rows,
          first_reader_verified=sorted(verified), checkpoint=cp["receipt"]["sha256"], node=node["NodeList"], new_policy_rollouts=0, optimizer_updates=0))


def audit(gpu):
    slurm_done(gpu)
    p = checked()
    raw = BASE / f"GPU_{gpu}/completed.json"
    data, labels = read(raw), read(LABELS)
    assert data["plan"] == labels["plan"] == p["identity_sha256"] and data["labels"] == sha(LABELS)
    assert data["optimizer_updates"] == data["new_policy_rollouts"] == 0
    assert data["checkpoint"] == p["source_checkpoint"]["receipt"]["sha256"]
    for row, label in zip(data["rows"], labels["rows"], strict=True):
        assert all(row[k] == v for k, v in label.items())
    train, held = ([r for r in data["rows"] if r["window"]["split"] == split] for split in ("train", "validation"))
    ep_train, ep_held = (np.array([r["window"]["episode_index"] for r in x]) for x in (train, held))
    assert not set(ep_train) & set(ep_held) and len(set(ep_held)) >= 20
    truth, y = (np.array([r["target_m"] for r in x]) for x in (held, train))
    weights = weight_by_episode(ep_train)
    predictions = {a: predict(features(held, a), ridge(features(train, a), y, weights, PENALTY)) for a in ARMS}
    errors = {a: 1000 * np.linalg.norm(z - truth, axis=-1) for a, z in predictions.items()}
    cosines = {a: (z * truth).sum(-1)/np.maximum(np.linalg.norm(z, axis=-1)*np.linalg.norm(truth, axis=-1), 1e-10)
               for a, z in predictions.items()}
    scopes = {"all": np.ones(len(held), dtype=bool)}
    for lead in LEADS:
        scopes[str(lead)] = np.array([r["lead"] == lead for r in held])
    results = {}
    for name, mask in scopes.items():
        groups = np.unique(ep_held[mask])
        x = {a: np.array([v[(ep_held == ep) & mask].mean() for ep in groups]) for a, v in errors.items()}
        c = {a: np.mean([v[(ep_held == ep) & mask].mean() for ep in groups]) for a, v in cosines.items()}
        draw = np.random.default_rng(276).integers(0, len(groups), (10000, len(groups)))
        interval = lambda v: np.quantile(v[draw].mean(1), [.025, .975]).tolist()
        results[name] = dict(episodes=len(groups), windows=int(mask.sum()), error_mm={a: float(v.mean()) for a, v in x.items()},
            direction_cosine=c, upper_comparisons={a: dict(vs_proprio=interval(x[a]-x["proprio"]),
                vs_same_frame_reordered=interval(x[a]-x[a+"_reordered"])) for a in ("native", "dinov2")})
    passed = {a: all(v[1] < 0 for v in r.values()) for a, r in results["all"]["upper_comparisons"].items()}
    rows = [dict(window=r["window"], lead=r["lead"], true=r["target_m"],
                 predictions={a: z[i].tolist() for a, z in predictions.items()}) for i, r in enumerate(held)]
    write(BASE / "verified.json", dict(utc=now(), status="completed", plan=p["identity_sha256"], extraction=sha(raw),
          train_episodes=len(set(ep_train)), train_windows=len(train), results=results, gate_passed=passed,
          held_layout=dict(Counter(r["window"]["task_index"] for r in held)), rows=rows, new_policy_rollouts=0))
    print(results, passed, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "label", "extract", "audit"))
    cli.add_argument("job", nargs="?")
    a = cli.parse_args()
    if a.stage == "freeze":
        freeze()
    elif a.stage == "label":
        label()
    elif a.stage == "extract":
        extract()
    else:
        audit(a.job)
