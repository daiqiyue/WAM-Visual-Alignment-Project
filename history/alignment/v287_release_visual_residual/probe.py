"""Isolate the visual part of expert release prediction using clean demonstrations."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v276_expert_release_waypoint import readout
from v286_terminal_release_readout import run as terminal


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
FOLDS = 5
ARMS = ("proprio", "joint_native", "cross_fitted_native", "cross_fitted_shuffled")


def freeze():
    assert not PLAN.exists()
    old = readout.checked()
    old_job, old_audit = (readout.BASE / "submission.txt").read_text().splitlines()[-2:]
    new_job, new_audit = (terminal.BASE / "submission.txt").read_text().splitlines()
    for job in (old_job, old_audit, new_job, new_audit):
        slurm_done(job)
    sources = [
        readout.BASE / f"GPU_{old_job}/completed.json",
        terminal.BASE / f"GPU_{new_job}/completed.json",
    ]
    proofs = [readout.BASE / "verified.json", terminal.RESULT]
    assert read(proofs[0])["extraction"] == sha(sources[0])
    assert read(proofs[1])["source"] == sha(sources[1])
    files = [*sources, *proofs, readout.PLAN, terminal.PLAN, Path(__file__), BASE / "PROBE_CPU.sbatch"]
    plan = dict(utc=now(), original_clean_only=True, checkpoint=old["source_checkpoint"]["receipt"]["sha256"],
                archives=list(map(str, sources)), arms=ARMS, folds=FOLDS, penalty=readout.PENALTY,
                measure="episode-macro Euclidean mm; episode-paired percentile intervals",
                primary="terminal held: cross_fitted_native versus joint_native",
                controls="same-cohort joint fit, proprio alone, and same-frame shuffled native features",
                nuisance="task, frame, current gripper pose and preceding motion only",
                expected_windows=[470, 103, 255, 53], shared_writes=0, new_policy_updates=0,
                sources={str(f): sha(f) for f in files})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)


def estimator(state, visual, target, episode):
    # Fit both nuisance functions in the same episode-disjoint folds.
    fold = np.searchsorted(np.unique(episode), episode) % FOLDS
    assert len(np.unique(fold)) == FOLDS
    assert all(len(set(fold[episode == e])) == 1 for e in np.unique(episode))
    weight = readout.weight_by_episode(episode)
    outcomes = np.concatenate((target, visual), axis=1)
    nuisance = np.empty_like(outcomes)
    for i in range(FOLDS):
        held = fold == i
        model = readout.ridge(state[~held], outcomes[~held], weight[~held], readout.PENALTY)
        nuisance[held] = readout.predict(state[held], model)
    residual = outcomes - nuisance
    visual_fit = readout.ridge(residual[:, 3:], residual[:, :3], weight, readout.PENALTY)
    state_fit = readout.ridge(state, outcomes, weight, readout.PENALTY)
    return state_fit, visual_fit


def design(rows, visual_name):
    state = readout.features(rows, "proprio")
    packed = readout.features(rows, visual_name)
    np.testing.assert_array_equal(packed[:, :state.shape[1]], state)
    return state, packed[:, state.shape[1]:]


def predict_residual(rows, name, model):
    state, visual = design(rows, name)
    state_fit, visual_fit = model
    nuisance = readout.predict(state, state_fit)
    return nuisance[:, :3] + readout.predict(visual - nuisance[:, 3:], visual_fit)


def groups(rows):
    return np.asarray([r["window"]["episode_index"] for r in rows])


def target(rows):
    return np.asarray([r["target_m"] for r in rows])


def compare(rows, predictions):
    y, episode = target(rows), groups(rows)
    unique = np.unique(episode)
    masks = [episode == i for i in unique]
    errors = {k: 1000 * np.linalg.norm(v - y, axis=1) for k, v in predictions.items()}
    means = {k: np.asarray([v[idx].mean() for idx in masks]) for k, v in errors.items()}
    draws = np.random.default_rng(28701).integers(0, len(masks), (10000, len(masks)))
    diffs = {k: means["cross_fitted_native"] - v for k, v in means.items() if k != "cross_fitted_native"}
    return dict(windows=len(rows), episodes=len(unique), mae_mm={k: float(v.mean()) for k, v in means.items()},
                visual_residual_minus_reference_ci={k: np.quantile(x[draws].mean(axis=1), [.025, .975]).tolist()
                                                    for k, x in diffs.items()}), errors


def run():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["original_clean_only"] and all(sha(f) == h for f, h in p["sources"].items())
    archives = [read(Path(f)) for f in p["archives"]]
    assert all(r["checkpoint"] == p["checkpoint"] and r["optimizer_updates"] == r["new_policy_rollouts"] == 0
               for r in archives)
    regular_train, regular_held, terminal_train, terminal_held = [
        [r for r in a["rows"] if r["window"]["split"] == s] for a in archives for s in ("train", "validation")
    ]
    assert [len(r) for r in (regular_train, regular_held, terminal_train, terminal_held)] == p["expected_windows"]
    train = regular_train + terminal_train
    assert not set(groups(train)) & set(groups(regular_held + terminal_held))
    y, episode = target(train), groups(train)
    weight = readout.weight_by_episode(episode)
    options = ("native", "native_reordered")
    fits = {name: estimator(*design(train, name), y, episode) for name in options}
    proprio = readout.ridge(readout.features(train, "proprio"), y, weight, readout.PENALTY)
    joint = readout.ridge(readout.features(train, "native"), y, weight, readout.PENALTY)
    results, rows = {}, {}
    expected = read(terminal.RESULT)
    for label, held in (("standard", regular_held), ("terminal", terminal_held)):
        predictions = dict(proprio=readout.predict(readout.features(held, "proprio"), proprio),
                           joint_native=readout.predict(readout.features(held, "native"), joint),
                           cross_fitted_native=predict_residual(held, options[0], fits[options[0]]),
                           cross_fitted_shuffled=predict_residual(held, options[1], fits[options[1]]))
        stats, errors = compare(held, predictions)
        old = expected["stats"][label]["mae_mm"]["with_terminal"]
        np.testing.assert_allclose([stats["mae_mm"]["proprio"], stats["mae_mm"]["joint_native"]],
                                   [old["proprio"], old["native"]], atol=1e-9, rtol=0)
        results[label] = stats
        rows[label] = [dict(window=r["window"], errors_mm={k: float(v[i]) for k, v in errors.items()})
                       for i, r in enumerate(held)]
    out = BASE / "verified.json"
    assert not out.exists()
    write(out, dict(utc=now(), plan=p["identity_sha256"], results=results, rows=rows,
                    original_clean_only=True, new_policy_updates=0, new_policy_rollouts=0))
    print(results, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    {"freeze": freeze, "run": run}[cli.parse_args().stage]()
