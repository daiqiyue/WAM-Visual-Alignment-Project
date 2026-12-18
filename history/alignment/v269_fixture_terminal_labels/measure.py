"""Keep observable terminal fixture motion and record censored clean windows separately."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v212_clean_bilateral_grasp_targets import labels
from v227_clean_metric_geometry.depth import read
from v265_clean_fixture_stage import mine
from v267_clean_fixture_motion import measure as prior


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"


def windows(states, pose_valid, terminal):
    """A positive can be observed early; a negative requires the whole horizon."""
    seen = np.array([*states, terminal], dtype=np.float64)
    valid = np.r_[pose_valid, True]
    n = len(states)
    for frame in range(8, n, prior.STRIDE):
        if not valid[frame] or not valid[frame-8]:
            continue
        last = min(frame + prior.HORIZON, n)
        future = np.flatnonzero(valid[frame+1:last+1]) + frame+1
        gap = seen[frame, 2]
        reduction = float(max(0., gap-seen[future, 2].min())) if len(future) else 0.
        witness = bool(reduction >= prior.THRESHOLD)
        complete = frame+prior.HORIZON <= n and valid[frame:last+1].all()
        closes = not seen[frame, 1] and bool(seen[future, 1].any())
        yield dict(frame=frame, placed=bool(seen[frame, 0]), closed=bool(seen[frame, 1]), joint_gap=float(gap), max_gap_reduction=reduction,
                   approaching_closed=witness, reaches_close=closes, horizon_complete=bool(complete),
                   observed_frame_count=len(future), censor_if_used_as_motion_negative=not (witness or complete),
                   terminal_included=bool(last == n))


def freeze():
    assert not PLAN.exists()
    p = prior.checked()
    old = read(prior.BASE / "verified.json")
    assert old["plan"] == p["identity_sha256"] and old["status"] == "completed"
    active = list(windows([(False, False, .8)]*10, np.ones(10, dtype=bool), (True, True, .02)))
    assert len(active) == 1 and active[0]["approaching_closed"] and active[0]["reaches_close"] and not active[0]["horizon_complete"]
    flat = list(windows([(False, False, .8)]*10, np.ones(10, dtype=bool), (False, False, .8)))
    assert flat[0]["censor_if_used_as_motion_negative"]
    paths = (Path(__file__), BASE / "REPLAY_CPU.sbatch", BASE / "AUDIT_CPU.sbatch", prior.PLAN, prior.BASE / "verified.json")
    p["sources"].update({str(f): sha(f) for f in paths})
    p.update(utc=now(), readout_include_verified_endpoint=True, original_windows_kept_causal=True,
             positive="matched original current pose and any matched future pose or verified closing endpoint within 16 steps",
             negative="original pose anchored full interval, censor if the window ends early without an observed positive")
    p["identity_sha256"] = digest({k: v for k, v in p.items() if k != "identity_sha256"})
    write(PLAN, p)
    print(p["identity_sha256"], flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["readout_include_verified_endpoint"] and p["future_joint_is_label_only"] and p["original_clean_only"]
    assert all(sha(f) == h for f, h in p["sources"].items())
    return p


def run(index):
    old_run = labels.original_run
    terminal = None

    def sample_terminal(env, case, settings, limits):
        nonlocal terminal
        answer = old_run(env, case, settings, limits)
        if answer["completed"]:
            # The terminal RGB is unused. Add only the same tracked physical quantity after the final command.
            place, close, _, address, scale = mine.predicates(env)
            terminal = (bool(env.env._eval_predicate(place)), bool(env.env._eval_predicate(close)),
                        float(abs(env.sim.data.qpos[address]) / scale))
            assert terminal[0] and terminal[1]
        else:
            terminal = None
        return answer

    def observe(states, pose):
        assert terminal is not None
        return windows(states, pose, terminal)

    p = checked()
    assert p["original_windows_kept_causal"]
    with (patch.multiple(prior, BASE=BASE, PLAN=PLAN, checked=checked, windows=observe),
          patch.object(labels, "original_run", sample_terminal)):
        prior.run(index)


def audit(array):
    with patch.multiple(prior, BASE=BASE, PLAN=PLAN, checked=checked):
        prior.audit(array)
    p = checked()
    result = read(BASE / "verified.json")
    assert result["plan"] == p["identity_sha256"]
    summary = {}
    for split in ("train", "validation"):
        summary[split] = {}
        for task in mine.TASKS:
            episodes = [r for r in result["rows"] if r["split"] == split and r["task"] == task]
            rows = [w for e in episodes for w in e["rows"]]
            assert all(w["censor_if_used_as_motion_negative"] == (not w["approaching_closed"] and not w["horizon_complete"]) for w in rows)
            summary[split][str(task)] = dict(horizon_positive=sum(r["approaching_closed"] for r in rows),
                close_event=sum(r["reaches_close"] for r in rows), episodes_with_close=sum(any(r["reaches_close"] for r in e["rows"]) for e in episodes),
                positives_with_short_future=sum(r["approaching_closed"] and not r["horizon_complete"] for r in rows),
                censored_motion_negatives=sum(r["censor_if_used_as_motion_negative"] for r in rows))
    write(BASE / "terminal_coverage.json", dict(utc=now(), status="completed", plan=p["identity_sha256"],
                                               source=sha(BASE / "verified.json"), scopes=summary))
    print(summary, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "audit"))
    cli.add_argument("key", nargs="?")
    a = cli.parse_args()
    if a.stage == "freeze":
        freeze()
    elif a.stage == "run":
        run(int(a.key))
    else:
        audit(a.key)
