"""Test the independently clean-fit teacher selector in mass-preserving wrist attention."""

from argparse import ArgumentParser
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID, predict, ridge, visual_design, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as original_data
from v248_wrist_target_residual.qualify import residual_fit
from v252_clean_teacher_confidence.probe import load
from v259_gallery_attention import probe as original
from v263_wrist_mass_preserving import screen as mass
from v263_wrist_mass_preserving.attention import wrist_attention
from v268_clean_target_map_selection import screen as select


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
RETRIEVE = original.gallery.retrieve


def ridge_map(states, tokens, base, residual):
    return predict(np.atleast_2d(states), base) + predict(visual_design(tokens), residual).ravel()


def train_and_verify(p):
    corpus, _ = original_data.checked()
    train, held = (load(corpus, split, path) for split, path in select.gallery.FEATURES.items())
    tokens = select.gallery.unit(train["visual"])
    supports = [r["views"]["wrist_image"]["target"]["support"] for r in train["rows"]]
    templates = select.gallery.unit(np.array([r[s].mean(0) for r, s in zip(tokens, supports, strict=True)]))
    ep = train["episode"]
    assert not set(ep) & set(held["episode"])
    task = train["states"][:, :10].argmax(1)
    fold_id = np.empty(len(ep), dtype=int)
    for t in np.unique(task):
        active = task == t
        fold_id[active] = np.searchsorted(np.unique(ep[active]), ep[active]) % p["folds"]
    atlas, regression = np.zeros((len(ep), 196)), np.zeros((len(ep), 196))
    for f in range(p["folds"]):
        selected = fold_id == f
        assert not set(ep[selected]) & set(ep[~selected])
        atlas[selected], regression[selected] = select.paired_maps(train, templates, ~selected,
                                                                  {k: train[k][selected] for k in ("states", "visual")})
    def errors(scores, t):
        return 256 * np.linalg.norm(GRID[scores.argmax(1)]-t, axis=1)
    delta = errors(atlas, train["coords"]) - errors(regression, train["coords"])
    fitted = ridge(select.design(train["states"], atlas, regression), delta[:, None], weight_by_episode(ep), .7)
    first, second = select.paired_maps(train, templates, np.ones(len(ep), dtype=bool), held)
    target = read(select.BASE / "verified.json")
    assert target["plan"] == p["identity_sha256"] and target["selected_gate"]
    selected = predict(select.design(held["states"], first, second), fitted).ravel() > 0
    assert ["ridge" if x else "gallery" for x in selected] == [r["chosen"] for r in target["rows"]]
    base = ridge(train["states"], train["soft"], weight_by_episode(ep), .1)
    residual = residual_fit(train["states"], train["soft"], train["visual"], ep)
    by_row = np.array([ridge_map(s, x, base, residual)[0] for s, x in zip(held["states"], held["visual"], strict=True)])
    assert np.max(np.abs(by_row - second)) < 1e-6 and np.array_equal(by_row.argmax(1), second.argmax(1))
    scale = float(np.quantile(np.abs(regression-regression.mean(1, keepdims=True)), .9))
    assert scale > 0
    return dict(selector=[a.tolist() for a in fitted], base=[a.tolist() for a in base],
                residual=[a.tolist() for a in residual], ridge_scale=scale, reproduced_validation_decisions=len(selected))


def freeze():
    assert not PLAN.exists()
    p = read(mass.PLAN)
    previous = read(mass.BASE / "verified.json")
    job = (mass.BASE / "submission.txt").read_text().splitlines()[0]
    slurm_done(job)
    old_gpu = mass.BASE / f"GPU_{job}/completed.json"
    assert previous["plan"] == p["identity_sha256"] and previous["source"] == sha(old_gpu)
    gate = read(select.PLAN)
    assert gate["no_ood_fit"] and all(sha(f) == h for f, h in gate["sources"].items())
    model = train_and_verify(gate)
    files = (Path(__file__), BASE / "FREEZE_CPU.sbatch", BASE / "SCREEN_GPU.sbatch", BASE / "AUDIT_CPU.sbatch", mass.PLAN,
             mass.BASE / "verified.json", old_gpu, select.PLAN, select.BASE / "verified.json")
    p["files"].update({str(f): sha(f) for f in files})
    p.update(utc=now(), reference_gallery=str(old_gpu), variant="clean-fit selection of two wrist maps with conserved wrist mass",
             teacher_choice=model)
    p["identity_sha256"] = digest({k: v for k, v in p.items() if k != "identity_sha256"})
    write(PLAN, p)
    print(p["identity_sha256"], model["reproduced_validation_decisions"], flush=True)


def mechanism(p, decisions=None):
    fitted = p["teacher_choice"]
    selector, base, residual = (tuple(np.asarray(a) for a in fitted[k]) for k in ("selector", "base", "residual"))
    scale_ratio = p["training_scale"] / fitted["ridge_scale"]

    def retrieve(state, tokens, states, templates, episodes):
        atlas, support = RETRIEVE(state, tokens, states, templates, episodes)
        regression = ridge_map(state, tokens, base, residual)
        use_ridge = predict(select.design(state[None], atlas[None], regression), selector).item() > 0
        if decisions is not None:
            decisions.append("ridge" if use_ridge else "gallery")
        return scale_ratio * regression[0] if use_ridge else atlas, support

    return retrieve


def run():
    p = read(PLAN)
    decisions = []
    with (patch.multiple(original, BASE=BASE, PLAN=PLAN, wrist_bias=wrist_attention),
          patch.object(original.gallery, "retrieve", mechanism(p, decisions))):
        original.run()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    result = read(out / "completed.json")
    active = [r for r in result["rows"] if r["support_episodes"]]
    assert len(decisions) == len(active)
    write(out / "teacher_decisions.json", dict(plan=p["identity_sha256"], source=sha(out / "completed.json"),
                                             rows=dict(zip([r["key"] for r in active], decisions, strict=True))))


def audit(job):
    out = BASE / f"GPU_{job}"
    decisions = read(out / "teacher_decisions.json")
    assert decisions["plan"] == read(PLAN)["identity_sha256"] and decisions["source"] == sha(out / "completed.json")
    with patch.multiple(mass, BASE=BASE, PLAN=PLAN):
        mass.audit(job)
    counts = {name: sum(choice == name for choice in decisions["rows"].values()) for name in ("ridge", "gallery")}
    write(BASE / "selection_readback.json", dict(plan=decisions["plan"], active_windows=sum(counts.values()), counts=counts,
                                                 source=sha(out / "teacher_decisions.json")))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "audit"))
    cli.add_argument("job", nargs="?")
    a = cli.parse_args()
    if a.stage == "freeze":
        freeze()
    elif a.stage == "run":
        run()
    else:
        audit(a.job)
