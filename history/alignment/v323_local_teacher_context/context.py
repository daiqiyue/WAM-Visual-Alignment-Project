"""Compare identical wrist patches with full-image and local encoder context."""

from argparse import ArgumentParser
from pathlib import Path
import os

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v182_joint_object_localization.probe import predict, ridge, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v309_clean_fixture_label_pool.labels import slurm
from v320_contact_lead_visual_probe import probe


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
CLEAN_CPU = "7231593"
WRIST = 1
PATCH_PX = 4
ROI_CELLS = 16
ARMS = ("proprio_time", "dino_global_roi", "dino_local_roi")


def origin(xy):
    """Upper left, aligned to the global encoder's patch lattice, in patch units."""
    low = np.floor(np.asarray(xy) / PATCH_PX - ROI_CELLS / 2 + .5).astype(int)
    return np.clip(low, 0, 128 // PATCH_PX - ROI_CELLS)


def freeze():
    p = probe.checked()
    validation = probe.BASE / "verified.json"
    audited = read(validation)
    assert audited["record"] == p["identity_sha256"] and audited["fit_clean_only"]
    raw = slurm(CLEAN_CPU)
    assert set(raw) == set(range(10))
    data = {}
    for t,j in raw.items():
        path = probe.BASE/f"CPU_{j}_t{t}/completed.json"
        recorded = read(path)
        assert recorded["plan"] == p["identity_sha256"] and sha(recorded["archive"]) == recorded["archive_sha256"]
        data[str(t)] = str(path)
    files = (Path(__file__), BASE/"GPU.sbatch", BASE/"CPU.sbatch", probe.PLAN, validation,
             *map(Path, data.values()), *map(Path, audited["sources"]))
    plan = dict(utc=now(), files={str(f):sha(f) for f in files}, source=p["identity_sha256"],
                clean_only=True, images="stored original clean wrist pixels, one frame per episode",
                old_features=audited["sources"], raw=data, arms=ARMS, encoder_context_cells=(32, 16),
                definition="64px crop from episode-cross-fitted proprio/time centre; same 224x224 input pixel region and patch lattice",
                gate="local ROI must improve both proprio and global ROI on held clean wrist via task-paired uncertainty",
                no_new_policy_updates=True, no_plus_read=True)
    plan["identity_sha256"] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert all(sha(f)==h for f,h in p["files"].items())
    return p


def centers(rows):
    features = np.asarray([r["proprio_time"] for r in rows])
    y = np.asarray([r["sample"]["views"][WRIST]["pixel_128"] for r in rows])/128
    held = np.array([r["sample"]["split"] == "validation" for r in rows])
    train = np.flatnonzero(~held)
    assert len(train) >= 15 and held.sum() >= 2
    groups = np.array_split(np.random.default_rng(323).permutation(train), 5)
    slices = [(np.setdiff1d(train, g), g) for g in groups] + [(train, np.flatnonzero(held))]
    result = np.full_like(y, np.nan)
    for tr,te in slices:
        assert not np.intersect1d(tr,te).size and (~held[tr]).all()
        model = ridge(features[tr], y[tr], weight_by_episode(tr), .7)
        result[te] = predict(features[te], model).clip(0,1)
    assert np.isfinite(result).all()
    return result*128


def extract():
    import torch
    from torch.nn import functional as F
    from transformers import Dinov2WithRegistersModel
    from v246_pregrasp_target_localization import recover_and_compare as encoder

    allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    p = checked()
    teacher, info = Dinov2WithRegistersModel.from_pretrained(str(encoder.DINO), local_files_only=True, output_loading_info=True)
    assert all(not info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
    teacher = teacher.eval().requires_grad_(False).cuda()
    patch = teacher.config.patch_size
    assert patch == 14 and teacher.config.hidden_size == 768
    project = torch.randn((768,32), generator=torch.Generator().manual_seed(32307)).cuda()/32**.5

    def encode(x, cells):
        out = teacher(pixel_values=x).last_hidden_state[:, 1+teacher.config.num_register_tokens:]
        assert out.shape == (len(x), cells**2, 768)
        return out.reshape(len(x), cells, cells, 768)

    def pool(region):
        x = F.layer_norm(region, (768,)) @ project
        x = F.normalize(x-x.mean(dim=(1,2),keepdim=True), dim=-1)
        return F.avg_pool2d(x.permute(0,3,1,2), 4).flatten(1).cpu().tolist()

    results = {}
    with torch.no_grad():
        for f in p["old_features"]:
            source = read(f)
            assert source["plan"] == p["source"] and source["action_reader_exact"]
            for t, rows in source["tasks"].items():
                indices = [i for i,r in enumerate(rows) if r["sample"]["views"][WRIST]["in_frame"]]
                eligible = [rows[i] for i in indices]
                locations = origin(centers(eligible))
                receipt = read(p["raw"][t])
                assert sha(receipt["archive"]) == receipt["archive_sha256"] and receipt["samples"] == len(rows)
                with np.load(receipt["archive"], allow_pickle=False) as a:
                    rgb = a["rgb"][indices,WRIST]
                assert rgb.shape==(len(indices),128,128,3) and rgb.dtype==np.uint8
                batch = []
                for at in range(0,len(eligible),8):
                    areas = locations[at:at+8]
                    images = torch.as_tensor(rgb[at:at+8],device="cuda").permute(0,3,1,2).float()/255
                    images = F.interpolate(images,(448,448),mode="bilinear",align_corners=False)
                    images = (images-images.new_tensor([.485,.456,.406])[None,:,None,None])/images.new_tensor([.229,.224,.225])[None,:,None,None]
                    crops = torch.stack([img[:, y*patch:(y+ROI_CELLS)*patch, x*patch:(x+ROI_CELLS)*patch]
                                         for img,(x,y) in zip(images,areas,strict=True)])
                    full = encode(images,32)
                    same = torch.stack([g[y:y+ROI_CELLS, x:x+ROI_CELLS] for g,(x,y) in zip(full,areas,strict=True)])
                    a, b = pool(same), pool(encode(crops,ROI_CELLS))
                    for j,(pi,pj) in enumerate(zip(a,b,strict=True)):
                        r = eligible[at+j]
                        batch.append(dict(sample=r["sample"],proprio_time=r["proprio_time"], origin=areas[j].tolist(),
                                          dino_global_roi=pi,dino_local_roi=pj))
                results[t] = batch
                print("CLEAN_FIXED_PATCH_CONTEXT", t, len(batch), flush=True)
    output = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    output.mkdir()
    write(output/"completed.json",dict(plan=p["identity_sha256"],tasks=results, frozen_teacher=True,
                                       current_scene_only=True,policy_updates=0))


def audit(job):
    from v166_clean_object_motion_readout.probe import slurm_done

    slurm_done(job)
    p=checked()
    f=BASE/f"GPU_{job}/completed.json"
    data=read(f)
    assert data["plan"]==p["identity_sha256"] and data["frozen_teacher"] and data["policy_updates"]==0
    records={}
    for t,rows in data["tasks"].items():
        actual=np.array([r["origin"] for r in rows]); np.testing.assert_array_equal(actual,origin(centers(rows)))
        xy=np.asarray([r["sample"]["views"][WRIST]["pixel_128"] for r in rows])/128
        code=np.asarray([r["proprio_time"] for r in rows]); cases=[r["sample"] for r in rows]
        valid=np.array([r["split"]=="validation" for r in cases]); episodes=np.array([r["episode"] for r in cases])
        assert len(set(episodes))==len(episodes)
        results={}
        for a in ARMS:
            x=code if a==ARMS[0] else np.c_[code,[r[a] for r in rows]]
            fit=ridge(x[~valid],xy[~valid],weight_by_episode(episodes[~valid]),.7)
            results[a]=np.linalg.norm((predict(x[valid],fit).clip(0,1)-xy[valid])*128,axis=-1)
        records[t]=dict(train=int((~valid).sum()),validation=int(valid.sum()),
                        errors={a:x.tolist() for a,x in results.items()},episodes=episodes[valid].tolist())
    assert len(records)==10
    draws=np.random.default_rng(323).integers(0,10,(10000,10))
    means={a:float(np.mean([e for d in records.values() for e in d["errors"][a]])) for a in ARMS}
    delta={}
    for control in ARMS[:2]:
        differences=np.array([(np.asarray(d["errors"][ARMS[2]])-d["errors"][control]).mean() for d in records.values()])
        delta[control]=np.quantile(differences[draws].mean(axis=1),[.025,.975]).tolist()
    verified=BASE/"verified.json"; assert not verified.exists()
    write(verified,dict(utc=now(),purpose=p["definition"],plan=p["identity_sha256"],source_sha256=sha(f),
                        pooled_mean_px=means, task_bootstrap_95_local_minus=delta, rows=records,
                        passes_clean_gate=all(v[1]<0 for v in delta.values()), plus_read=False, policy_updates=0))
    print("LOCAL_CONTEXT_CLEAN",means,delta,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","extract","audit"))
    cli.add_argument("args",nargs="*")
    a=cli.parse_args()
    {"freeze":freeze,"extract":extract,"audit":audit}[a.stage](*a.args)
