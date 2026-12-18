"""Fit and score matched clean goal-presence readouts."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from ..camera_geometry_gate.qualify import read, sha, write
from .extract import HERE, LOCK, SAMPLES, locked


ARMS = ("proprio_time", "fixed_image_grid", "receiver_aligned")


def load_task(task, design):
    paths = sorted(SAMPLES.glob(f"task_{task}_GPU_*/verified.json"))
    accepted = [p for p in paths if read(p)["eligible"]]
    p, = accepted
    proof = read(p)
    assert proof["lock"] == sha(LOCK) and proof["task"] == task
    assert proof["plus_training_inputs"] == proof["policy_rollouts"] == 0
    assert all(sha(Path(file)) == value for file, value in proof["assets"].items())
    observations = read(p.with_name("timesteps.json"))
    expected = {r["episode"]: r["split"] for r in design["tasks"][str(task)]["records"]}
    assert len(expected) == proof["episodes"] and len(observations) == proof["role_rows"]
    assert {r["episode"] for r in observations} == expected.keys()
    assert all(r["split"] == expected[r["episode"]] and r["state"] == r["frame"] + 1 for r in observations)
    assert len({(r["episode"], r["frame"], r["role"]) for r in observations}) == len(observations)
    state = np.asarray([r["proprio"] for r in observations], dtype=np.float64)
    time = np.asarray([r["frame"] / 520. for r in observations])[:, None]
    base = np.column_stack((time, time**2, state))
    with np.load(p.with_name("descriptors.npz"), allow_pickle=False) as data:
        images = (data["fixed"], data["aligned"])
    assert all(x.shape == (len(observations), 576) and np.isfinite(x).all() for x in images)
    arrays = dict(zip(ARMS, [base, *(np.column_stack((base, x)) for x in images)], strict=True))
    return observations, arrays, p


def train(x, y):
    location = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-5] = 1.
    z = np.column_stack(((x-location)/scale, np.ones(len(x))))
    scale_penalty = .025
    # The role can be constant on valid clean training frames.
    initial = np.zeros(z.shape[-1])
    initial[-1] = np.log((1 + y.sum())/(1 + len(y) - y.sum()))
    if (y == y[0]).all():
        return location, scale, initial

    def loss(b):
        logits = z @ b
        regularizer = .5 * scale_penalty * np.square(b[:-1]).sum()
        gradient = z.T @ (expit(logits) - y) / len(y)
        gradient[:-1] += scale_penalty * b[:-1]
        return np.mean(np.logaddexp(0, logits) - logits*y) + regularizer, gradient

    result = minimize(loss, initial, method="L-BFGS-B", jac=True, options={"maxiter": 350, "ftol": 1e-11})
    assert result.success and np.isfinite(result.x).all(), result.message
    return location, scale, result.x


def fit_task(task, rows, inputs, root):
    indices = defaultdict(list)
    for i, row in enumerate(rows):
        indices[row["role"]].append(i)
    predictions, weights, models = {}, {}, []
    for index, (role, members) in enumerate(sorted(indices.items())):
        learn = [i for i in members if rows[i]["split"] == "train"]
        test = [i for i in members if rows[i]["split"] == "validation"]
        assert learn and test
        assert {rows[i]["episode"] for i in learn}.isdisjoint(rows[i]["episode"] for i in test)
        for i in test:
            predictions[i] = dict(rows[i], task=task, probabilities={})
        for arm, matrix in inputs.items():
            location, scale, coefficient = train(matrix[learn], np.asarray([rows[i]["label"] for i in learn]))
            key = f"role_{index}_{arm}"
            weights.update({key+"_mean": location, key+"_scale": scale, key+"_linear": coefficient})
            estimates = expit((matrix[test]-location)/scale @ coefficient[:-1] + coefficient[-1])
            for i, value in zip(test, estimates, strict=True):
                predictions[i]["probabilities"][arm] = float(value)
        models.append(dict(index=index, role=role, train_samples=len(learn), validation_samples=len(test)))
    checkpoint = root / f"task_{task}.npz"
    np.savez_compressed(checkpoint, **weights)
    return list(predictions.values()), dict(task=task, roles=models, path=str(checkpoint), sha256=sha(checkpoint))


def balanced_accuracy(y, guess):
    if len(np.unique(y)) != 2:
        return None
    return float(.5*(guess[y == 1].mean() + (1-guess[y == 0]).mean()))


def metrics(rows, arm):
    by_role, by_state, by_time = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        by_role[r["task"], r["role"]].append(r)
        by_state[r["task"], r["episode"], r["frame"]].append(r)
        by_time[r["task"], r["role"], r["frame"]//40].append(r)

    def predictions(collection):
        return (np.asarray([r["label"] for r in collection], dtype=int),
                np.asarray([r["probabilities"][arm] for r in collection]))

    roles = {}
    for key, collection in sorted(by_role.items()):
        y, p = predictions(collection)
        accuracy = balanced_accuracy(y, p >= .5)
        auc = None
        if accuracy is not None:
            n = int(y.sum())
            auc = float((rankdata(p)[y == 1].sum() - n*(n+1)/2)/(n*(len(y)-n)))
        roles[key] = dict(balanced_accuracy=accuracy, auc=auc, samples=len(y), positives=int(y.sum()))
    exact_partial, false_complete, missing = [], 0, 0
    for collection in by_state.values():
        y, p = predictions(collection)
        if len(np.unique(y)) == 2:
            decisions = p >= .5
            exact_partial.append(bool(np.array_equal(decisions, y)))
            missing += int((y == 0).sum())
            false_complete += int(decisions[y == 0].sum())
    within_time = []
    for collection in by_time.values():
        if len({r["episode"] for r in collection}) < 2:
            continue
        y, p = predictions(collection)
        value = balanced_accuracy(y, p >= .5)
        if value is not None:
            within_time.append(value)
    y, p = predictions(rows)
    p = np.clip(p, 1e-7, 1-1e-7)
    verified = [r for r in roles.values() if r["balanced_accuracy"] is not None]
    assert verified and exact_partial and missing
    avg = lambda key: float(np.mean([r[key] for r in verified]))
    return dict(balanced_accuracy=avg("balanced_accuracy"), auc=avg("auc"),
                binary_logloss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),
                partial_exact=float(np.mean(exact_partial)), partial_states=len(exact_partial),
                false_complete=false_complete/missing, missing_goals=missing,
                within_time_balanced=float(np.mean(within_time)) if within_time else None,
                within_time_cells=len(within_time),
                roles=[dict(task=k[0], role=k[1], **v) for k, v in roles.items()])


def fit(root):
    design = locked()
    root.mkdir()
    rows, weights, sources = [], [], {}
    for t in range(10):
        observations, features, p = load_task(t, design)
        predicted, model = fit_task(t, observations, features, root)
        rows.extend(predicted)
        weights.append(model)
        sources[str(p)] = sha(p)
    assert len({r["episode"] for r in rows}) == design["episodes"][1] == 70
    scores = {arm: metrics(rows, arm) for arm in ARMS}
    candidate = scores["receiver_aligned"]
    gate = all(candidate["balanced_accuracy"] >= scores[k]["balanced_accuracy"] + .03
               and candidate["partial_exact"] > scores[k]["partial_exact"] for k in ARMS[:-1])
    gate = gate and candidate["false_complete"] <= .05
    table = root / "clean_validation_predictions.json"
    write(table, rows)
    write(root/"verified.json", dict(lock=sha(LOCK), scores=scores, fit=weights, sources=sources,
          predictions_sha256=sha(table), local_gate=gate, plus_training_inputs=0, policy_rollouts=0,
          episodes=dict(train=design["episodes"][0], validation=design["episodes"][1])))
    for key, values in scores.items():
        print(key, {k: v for k, v in values.items() if k != "roles"}, flush=True)
    print("Clean readout gate", gate, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    fit(parser.parse_args().out)
