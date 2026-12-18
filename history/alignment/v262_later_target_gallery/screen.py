"""Check clean exemplar retrieval at both phases of genuine two-object handoffs."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v182_joint_object_localization.probe import GRID
from v201_clean_foreground_support import masks
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import measure, recover_and_compare as encoder
from v259_gallery_attention import probe as fixed


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
HANDOFF = BASE.parent / "v193_clean_object_handoff/external_context_coverage.json"
MASKS = masks.BASE / "verified.json"
ARMS = ("first_grasp_gallery", "added_earlier", "added_earlier_and_later")


def freeze():
    assert not PLAN.exists()
    x = read(HANDOFF)
    proof = read(MASKS)
    assert x["only_original_clean"] and proof["original_clean_only"] and proof["plan"] == masks.checked()["identity_sha256"]
    files = (Path(__file__), BASE / "SCREEN_GPU.sbatch", BASE / "AUDIT_CPU.sbatch", HANDOFF, MASKS, fixed.PLAN)
    sources = {str(f): sha(f) for f in files}
    targets = {}
    for path, expected in proof["sources"].items():
        assert sha(path) == expected
        d = read(path)
        assert d["plan"] == proof["plan"] and sha(d["coverage"]) == d["coverage_sha256"]
        sources.update({path: expected, d["coverage"]: d["coverage_sha256"]})
        with np.load(d["coverage"], allow_pickle=False) as values:
            for row, grid in zip(d["rows"], values["coverage"], strict=True):
                if row["camera"] != "wrist_image":
                    continue
                compact = measure.compact(grid)
                if compact is not None:
                    key = (row["episode"], row["frame"], row["object"])
                    assert key not in targets
                    targets[key] = compact
    fit, evaluate, coverage = [], [], Counter()
    for pair in x["pairs"]:
        assert sha(pair["source"]) == pair["source_sha256"]
        sources[pair["source"]] = pair["source_sha256"]
        ep, task, split = (pair[k] for k in ("episode", "task_index", "split"))
        assert pair["earlier"]["next_object"] != pair["later"]["next_object"]
        samples = []
        for phase in ("earlier", "later"):
            frame, target = (pair[phase][k] for k in ("frame", "next_object"))
            support = targets.get((ep, frame, target))
            coverage[f"{split}_{phase}"] += int(support is not None)
            if support is not None:
                samples.append(dict(window=dict(episode_index=ep, task_index=task, frame=frame, split=split),
                                    phase=phase, target=target, support=support))
        coverage[f"{split}_both"] += int(len(samples) == 2)
        if split == "validation":
            evaluate.extend(samples)
        elif len(samples) == 2:
            assert split == "train"
            fit.extend(samples)
    assert len(fit) == 86 and len(evaluate) == 30
    assert not ({r["window"]["episode_index"] for r in fit} & {r["window"]["episode_index"] for r in evaluate})
    p = dict(utc=now(), original_clean_only=True, no_future_inputs=True, coverage=dict(coverage),
             fit=fit, evaluate=evaluate, arms=ARMS, sources=sources,
             primary="held-out later-object localization versus the same bank with earlier examples only",
             gate="paired later error lower than earlier-only and improvement interval upper below zero; no decision for unsupported tasks")
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], dict(coverage), flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["original_clean_only"] and p["no_future_inputs"] and all(sha(f) == h for f, h in p["sources"].items())
    return p


def run():
    import torch
    from transformers import Dinov2WithRegistersModel
    from v6.data import Windows

    a = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    p = checked()
    fixed.checked()
    _, known_states, known_templates, known_episodes = fixed.training_gallery()
    teacher, info = Dinov2WithRegistersModel.from_pretrained(str(encoder.DINO), local_files_only=True, output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
    teacher.eval().requires_grad_(False).cuda()
    projection = torch.randn(768, 64, generator=torch.Generator().manual_seed(24601)).cuda() / 8
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"GPU_{job}"
    out.mkdir()

    def encode(data, row):
        w = row["window"]
        item = data.at(w)
        assert item["split"] == w["split"] and item["current_index"] == w["frame"]
        current = item["current"]
        state = np.r_[np.eye(10)[w["task_index"]], current.proprio, w["frame"] / 520]
        features = encoder.teacher_grid(teacher, current, projection)[1].cpu().numpy().astype(np.float16).astype(np.float32)
        return state, fixed.gallery.unit(features)

    rows, additions = [], []
    with torch.no_grad():
        training = Windows("train")
        for row in p["fit"]:
            state, features = encode(training, row)
            vector = fixed.gallery.unit(features[row["support"]["support"]].mean(0))
            additions.append((state, vector, row["window"]["episode_index"], row["phase"]))
        banks = {}
        for method in ARMS:
            add = additions if method == ARMS[2] else [u for u in additions if u[3] == "earlier"] if method == ARMS[1] else []
            banks[method] = (np.vstack([known_states, *[u[0] for u in add]]),
                             np.vstack([known_templates, *[u[1] for u in add]]),
                             np.r_[known_episodes, np.array([u[2] for u in add], dtype=int)])
        held = Windows("validation")
        for row in p["evaluate"]:
            state, features = encode(held, row)
            got = {}
            for method, (states, features_bank, episodes) in banks.items():
                assert row["window"]["episode_index"] not in episodes
                score, selected = fixed.gallery.retrieve(state, features, states, features_bank, episodes)
                got[method] = dict(tile=int(score.argmax()), training_episodes=episodes[selected].tolist())
            rows.append(dict(window=row["window"], result=got))
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], job=job, node=a["NodeList"], rows=rows,
                                       original_clean_only=True, new_rollouts=0, training_updates=0))


def audit(job):
    slurm_done(job)
    p = checked()
    proof = BASE / f"GPU_{job}/completed.json"
    x = read(proof)
    assert x["plan"] == p["identity_sha256"] and x["original_clean_only"] and x["new_rollouts"] == x["training_updates"] == 0
    fields = {}
    for phase in ("earlier", "later"):
        matrix = []
        for a, label in zip(x["rows"], p["evaluate"], strict=True):
            assert a["window"] == label["window"]
            if label["phase"] != phase:
                continue
            values = []
            for method in ARMS:
                point = a["result"][method]
                assert len(set(point["training_episodes"])) == len(point["training_episodes"]) and 0 <= point["tile"] < 196
                assert a["window"]["episode_index"] not in point["training_episodes"]
                values.append(float(256 * np.linalg.norm(GRID[point["tile"]] - label["support"]["center"])))
            matrix.append(values)
        v = np.array(matrix)
        indices = np.random.default_rng(262).integers(0, len(v), (10000, len(v)))
        delta = (v[:, 2] - v[:, 1])[indices].mean(1)
        fields[phase] = dict(windows=len(v), mean_error_px=dict(zip(ARMS, v.mean(0).tolist(), strict=True)),
                             later_templates_delta_ci95=np.quantile(delta, (.025, .975)).tolist(),
                             improved=int((v[:, 2] < v[:, 1]).sum()))
    write(BASE / "verified.json", dict(utc=now(), status="completed", plan=p["identity_sha256"], proof_sha256=sha(proof), scores=fields,
                                        later_readout_gate=fields["later"]["later_templates_delta_ci95"][1] < 0))
    print(fields, flush=True)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("freeze", "run", "audit"))
    ap.add_argument("job", nargs="?")
    args = ap.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        run()
    else:
        audit(args.job)
