"""Keep v227 frozen while validating interior-pixel metric depth."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v227_clean_metric_geometry import depth


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ORIGINAL_PLAN = BASE.parent / "plan.json"
STATIC_GEOMS = ("floor", "table_visual", "wall_left_visual", "wall_right_visual",
                "wall_front_visual", "wall_rear_visual")


def stable_labels(seg):
    """Exclude pixels whose 5x5 neighborhood disagrees on geometry identity."""
    height, width = seg.shape[:2]
    interior = seg[2:-2, 2:-2]
    stable = np.ones(interior.shape[:2], dtype=bool)
    for dy in range(5):
        for dx in range(5):
            stable &= np.all(seg[dy:height-4+dy, dx:width-4+dx] == interior, axis=-1)
    result = np.zeros((height, width), dtype=bool)
    result[2:-2, 2:-2] = stable
    return result


def geometry_check(sim, camera, seg, metres, geom_type, plane_type, box_type):
    """Compare raw and stable pixels against known analytic simulator surfaces."""
    model, data = sim.model, sim.data
    index = model.camera_name2id(camera)
    rotation = data.cam_xmat[index].reshape(3, 3)
    origin = data.cam_xpos[index]
    focal = .5 * depth.RAYS / np.tan(np.deg2rad(.5 * model.cam_fovy[index]))
    interior = stable_labels(seg)
    residuals = {mode: [] for mode in ("raw", "interior")}
    details = {}
    for name in STATIC_GEOMS:
        if name not in model.geom_names:
            continue
        gid = model.geom_name2id(name)
        kind = model.geom_type[gid]
        if kind not in (plane_type, box_type):
            continue
        mask = (seg[..., 0] == geom_type) & (seg[..., 1] == gid)
        values = {}
        for mode, agree in (("raw", mask), ("interior", mask & interior)):
            y, x = np.where(agree)
            if len(x) < 48:
                continue
            pick = np.linspace(0, len(x)-1, num=min(len(x), 128), dtype=np.int64)
            x, y = x[pick], y[pick]
            radius = .5 * depth.RAYS
            ray = np.stack(((x+.5-radius)/focal, (y+.5-radius)/focal, -np.ones(len(x))), axis=1)
            world = (ray * metres[y, x, None]) @ rotation.T + origin
            local = (world - data.geom_xpos[gid]) @ data.geom_xmat[gid].reshape(3, 3)
            error = abs(local[:, 2]) if kind == plane_type else abs((abs(local) - model.geom_size[gid]).max(axis=1))
            residuals[mode].extend(error.tolist())
            values[mode] = {"hits": len(error), "p95_metres": float(np.quantile(error, .95))}
        if values:
            details[name] = values
    if not residuals["interior"]:
        return None
    q = float(np.quantile(residuals["interior"], .95))
    raw_q = float(np.quantile(residuals["raw"], .95))
    result = dict(hits=len(residuals["interior"]), p95_metres=q,
                  raw_p95_metres=raw_q, per_geom=details)
    if raw_q >= .003 or q >= .003:
        print("DEPTH_BOUNDARY_AUDIT", camera, result, flush=True)
    assert np.isfinite(q) and q < .003, (camera, result)
    return result


def freeze():
    original = depth.read(ORIGINAL_PLAN)
    assert original["identity_sha256"] == digest({k: v for k, v in original.items() if k != "identity_sha256"})
    assert all(sha(p) == h for p, h in original["source_sha256"].items())
    scope = dict(original, utc=now(), original_failed_plan=original["identity_sha256"],
                 validation_sampling="5x5 same segmentation ID; raw and interior residuals reported; same 3mm gate")
    immutable = (ORIGINAL_PLAN, Path(__file__), BASE/"RECOVERY_GPU.sbatch", BASE/"RECOVERY_CPU.sbatch")
    scope["source_sha256"] = {**original["source_sha256"], **{str(p): sha(p) for p in immutable}}
    del scope["identity_sha256"]
    scope["identity_sha256"] = digest(scope)
    assert not PLAN.exists()
    write(PLAN, scope)
    print("RECOVERY_PLAN", scope["identity_sha256"], scope["selected_views"], flush=True)


def self_test():
    seg = np.ones((256, 256, 2), dtype=np.int32)
    seg[:, 128:, 1] = 2
    stable = stable_labels(seg)
    assert stable[8, 8] and stable[8, 150] and not stable[0].any()
    assert not stable[:, 126:130].any() and stable[8, 125] and stable[8, 130]
    print("DEPTH_STABLE_PIXEL_TEST_PASSED", int(stable.sum()), flush=True)


def main(stage):
    self_test()
    if stage == "freeze":
        freeze()
        return
    if stage == "test":
        return
    depth.BASE, depth.PLAN, depth.physical_geometry_residual = BASE, PLAN, geometry_check
    if stage == "audit":
        depth.audit()
    else:
        depth.replay(pilot=(stage == "pilot"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("test", "freeze", "pilot", "replay", "audit"))
    main(parser.parse_args().stage)
