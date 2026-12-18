"""Joint location and physical response supervision on the original native reader."""

from argparse import ArgumentParser
from pathlib import Path
import json
import os
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v168_clean_object_motion_alignment import qualify as native
from v184_query_free_wrist_policy import production as wrist
from v195_clean_action_response import screen as physical
from v200_joint_response_alignment import qualification as response
from v202_joint_response_training import production as motion


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
START, SMOKE, FULL = 5000, 16, 5000
ARMS = ("location", "response")


def freeze():
    native.assert_training_allowed()
    a, b = wrist.checked(), motion.checked()
    assert a["base_sha"] == b["base_5k_sha256"]
    assert all(a[k] == b[k] for k in ("cases", "protocol", "control", "validation"))
    episodes = {r["episode_index"]: r for r in physical.read(ROOT / "dataset_split_v3.json")["episodes"]
                if r["split"] == "train"}

    def verify(window):
        demo = episodes[window["episode_index"]]
        assert window["split"] == "train" and window["task_index"] == demo["task_index"]
        assert 0 <= window["frame"] < demo["length"]

    rows = []
    for i, (x, y) in enumerate(zip(a["matched_schedule"], b["matched_schedule"], strict=True)):
        assert x["index"] == y["index"] == START + i
        assert x["window"] == y["window"] and x["reference"] == y["reference"]
        verify(x["window"])
        assert bool(x["label"]) == bool(y["label"]) == (i % 4 == 3)
        labels = dict(zip(ARMS, (x["label"], y["label"]), strict=True)) if x["label"] else {}
        for label in labels.values():
            verify(label["window"])
        rows.append(dict(index=x["index"], window=x["window"], reference=x["reference"], labels=labels))
    assert len(rows) == FULL and len({r["window"]["episode_index"] for r in rows}) == len(episodes) == 308
    assert sum(bool(row["labels"]) for row in rows) == 1250
    label_files = dict(location=a["clean_pairs"], response=str(physical.SOURCE))
    pathnames = [Path(__file__), wrist.PLAN, motion.PLAN, Path(wrist.__file__), Path(native.__file__),
                 Path(response.__file__), Path(wrist.qualify.__file__), ROOT / "dataset_split_v3.json",
                 Path(a["supervisor"]), Path(b["readout"]), *map(Path,label_files.values()),
                 *(BASE / script for script in ("GPU.sbatch", "CPU.sbatch"))]
    p = dict(utc=now(), original_clean_only=True, plus_not_used_for_fit=True,
             weights=dict(location=.5*a["calibration"], response=.5*b["weight"]),
             fraction_of_each_original_coefficient=.5, parent_5k_sha256=a["base_sha"],
             readouts=dict(location=a["supervisor"], response=b["readout"]), label_files=label_files,
             controls=dict(native=a["control"], location=a["identity_sha256"], response=b["identity_sha256"]),
             validation=a["validation"], cases=a["cases"], protocol=a["protocol"], rows=rows,
             shared_writes=0, preserves_784=True, native_action_and_optimizer=True,
             sources={str(f):sha(f) for f in pathnames})
    p["identity_sha256"] = digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    print("LOCKED_MATCHED_JOINT_SUPERVISION", len(rows), p["weights"], flush=True)


def checked():
    p = physical.read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k,v in p.items() if k != "identity_sha256"})
    assert all(sha(path) == h for path,h in p["sources"].items())
    assert p["original_clean_only"] and p["plus_not_used_for_fit"] and p["shared_writes"] == 0
    return p


def readouts(p):
    import torch

    source = wrist.qualify.source
    dino = torch.randn((2048, source.FEATURE_WIDTH), generator=torch.Generator().manual_seed(source.PROJECTION_SEED))
    projection = dino.cuda() / source.FEATURE_WIDTH ** .5
    tasks = sorted({r["labels"]["location"]["window"]["task_index"] for r in p["rows"] if r["labels"]})
    fit = wrist.fitted_readout(p["readouts"]["location"],tasks)
    archived = physical.read(p["readouts"]["response"])
    assert archived["trained_only_original_clean"]
    head = (torch.tensor(archived["weights"], device="cuda",dtype=torch.float32),
            {part: {k:torch.tensor(v,device="cuda",dtype=torch.float32) for k,v in vals.items()}
             for part,vals in archived["bias"].items()})
    field = (torch.randn(2048,16,generator=torch.Generator().manual_seed(19600)) / 2048 ** .5).cuda()
    return {
        "location": (native.seed, lambda mem,item,label: wrist.auxiliary(mem,item,label,None,projection,fit),
                     wrist.qualify.direct_wrist),
        "response": (response.seed, lambda mem,item,label: native.auxiliary(mem,item,label,None,field,head),
                     native.assert_current),
    }


def step(rt,opt,data,row,weights,heads,inspect=False):
    import torch

    i = row["index"]
    item = data.at(row["window"])
    assert item["split"] == "train" and item["key"] == row["reference"]["key"] and rt.teacher is None
    rt.train_mode()
    opt.zero_grad(set_to_none=True)
    fm,_ = native.actor(rt,item,i)
    fm.backward()
    video = None
    if item["future_valid"].all():
        ordinary = rt.video_training_pass(item["current"],item["future_rgb"],110000+i)
        ordinary.backward()
        video = float(ordinary.detach())
    auxiliary, evidence = {}, {}
    for arm,label in row["labels"].items():
        tag, readout,support = heads[arm]
        sample = data.at(label["window"])
        assert sample["split"] == "train"
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(tag(label))
            torch.cuda.manual_seed_all(tag(label))
            memory = native.current(rt,sample,tag(label))
            loss = readout(memory,sample,label)
            if inspect:
                params = [p for p in rt.e.transformer.parameters() if p.requires_grad]
                direct,*video_lora = torch.autograd.grad(loss,[memory,*params],retain_graph=True,allow_unused=True)
                support(direct)
                magnitude = sum(float(v.float().square().sum()) for v in video_lora if v is not None)**.5
                assert magnitude > 0 and np.isfinite(magnitude)
                evidence[arm] = dict(scaled_video_lora_norm=weights[arm]*magnitude,
                                     zero_future_direct=True)
            (weights[arm]*loss).backward()
            auxiliary[arm] = float(loss.detach())
    clip = torch.nn.utils.clip_grad_norm_([p for p in rt.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(clip) and torch.isfinite(fm) and np.isfinite(list(auxiliary.values())).all()
    opt.step()
    return dict(step=i+1,key=item["key"],action=float(fm.detach()),video=video, auxiliary=auxiliary,
                gradient=evidence)


def validation(rt,p,heads,full):
    import torch

    rt.model.eval()
    data = native.Windows("validation")
    action, labels = [], {}
    with torch.no_grad():
        for i in p["validation"] if full else p["validation"][::7]:
            item = data.get(i)
            prediction = native.normalized_actions(rt.predict_action(item["current"],168000+i),rt.adapter.stats)
            error = np.abs(prediction[:,:6] - item["actions"][:,:6])
            mask = item["action_mask"][:,:6].astype(bool)
            action.append(dict(key=item["key"],mae=float(error[mask].mean())))
        for arm,(tag,readout,_) in heads.items():
            pool = physical.read(p["label_files"][arm])["rows"]["validation"]
            assert all(row["window"]["split"] == "validation" for row in pool)
            selected = pool if full else pool[::max(1,len(pool)//12)][:12]
            points = []
            for row in selected:
                item = data.at(row["window"])
                memory = native.current(rt,item,tag(row))
                points.append(dict(key=item["key"],value=float(readout(memory,item,row).detach())))
            labels[arm] = points
    return dict(action=action,auxiliary=labels,action_mae=float(np.mean([a["mae"] for a in action])))


def run(mode, prior_job=None):
    import torch
    from v34.verify_training import same_values
    from v92_checkpoint_io.checkpoint import load, save
    from v98_native_relation_qualification.qualify import state

    node = allocation()
    native.assert_training_allowed()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p = checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}_{mode}"
    out.mkdir()
    rt = native.restore(out/"runtime",native.native_plan())
    opt = native.optimizer(rt)
    data = native.Windows("train")
    parent,checkpoint = native.pinned_model("none")
    assert checkpoint["sha256"] == p["parent_5k_sha256"]
    warm = load(checkpoint["receipt"],rt,parent,opt)
    assert warm["step"] == START and rt.teacher is None
    prefix = []
    if mode == "full":
        proof = physical.read(BASE/"verified_smoke.json")
        assert prior_job == proof["job"] and proof["plan"] == p["identity_sha256"] and proof["restore_exact"]
        prefix = read_trace(Path(proof["trace"]))
        assert len(prefix) == SMOKE and sha(proof["trace"]) == proof["trace_sha256"]
        assert load(proof["checkpoint"],rt,p,opt)["step"] == START + SMOKE
        assert native.fingerprint(rt.model) == proof["fingerprint"]
        for row in p["rows"][:SMOKE]:
            data.at(row["window"])
            for label in row["labels"].values():
                data.at(label["window"])
    end = FULL if mode == "full" else SMOKE
    trace = out/"updates.jsonl"
    with patch.object(native,"prediction",response.prediction):
        heads = readouts(p)
        if not prefix:
            write(out/"initial_subset.json",validation(rt,p,heads,full=False))
            assert load(checkpoint["receipt"],rt,parent,opt)["step"] == START
        with trace.open("x",buffering=1) as stream:
            for logged in prefix:
                stream.write(json.dumps(logged)+"\n")
            for i in range(len(prefix),end):
                row = p["rows"][i]
                entry = step(rt,opt,data,row,p["weights"],heads,inspect=i==3)
                if i < 4:
                    assert all(entry[k] == row["reference"][k] for k in ("key","action","video"))
                stream.write(json.dumps(entry)+"\n")
                if i < 4 or (i+1) % 100 == 0:
                    print("ACTUAL_JOINT_AUXILIARY_UPDATE",i+1,flush=True)
                if mode == "full" and i+1 in (2500,FULL):
                    write(out/f"validation_{entry['step']}.json",validation(rt,p,heads,full=True))
        if mode == "smoke":
            write(out/"final_subset.json",validation(rt,p,heads,full=False))
    coverage = data.coverage_report()
    assert coverage["split"] == "train" and (mode != "full" or coverage["unique_episodes"] == 308)
    final_step = START+end
    saved = save(out/f"checkpoint_{final_step}.pt.gz",rt,opt,final_step,coverage,p)
    sample = native.Windows("validation").get(0)["current"]
    command = rt.predict_action(sample,19)
    exact = state(rt,opt)
    with torch.no_grad():
        next(w for w in rt.model.parameters() if w.requires_grad).add_(.01)
        next(iter(opt.state.values()))["exp_avg"].add_(.02)
        torch.rand(3,device="cuda")
    assert load(saved,rt,p,opt)["step"] == final_step and same_values(exact,state(rt,opt))
    assert np.array_equal(rt.predict_action(sample,19),command) and rt.teacher is None
    write(out/"completed.json",dict(utc=now(),job=os.environ["SLURM_JOB_ID"],node=node["NodeList"],
        plan=p["identity_sha256"],updates=end,new_updates=end-len(prefix),mode=mode,coverage=coverage,
        checkpoint=saved,restore_exact=True,shared_writes=0,teacher_absent=True,
        fingerprint=native.fingerprint(rt.model),trace=str(trace),trace_sha256=sha(trace)))


def read_trace(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit(mode,job):
    slurm_done(job)
    p = checked()
    out = BASE/f"GPU_{job}_{mode}"
    result = physical.read(out/"completed.json")
    assert result["plan"] == p["identity_sha256"] and result["restore_exact"] and result["teacher_absent"]
    assert result["shared_writes"] == 0 and sha(result["checkpoint"]["path"]) == result["checkpoint"]["sha256"]
    trace = Path(result["trace"])
    assert sha(trace) == result["trace_sha256"]
    rows = read_trace(trace)
    end = FULL if mode == "full" else SMOKE
    assert len(rows) == result["updates"] == end
    for row,spec in zip(rows,p["rows"][:end],strict=True):
        assert row["step"] == spec["index"]+1 and row["key"] == spec["reference"]["key"]
        assert set(row["auxiliary"]) == set(spec["labels"]) and np.isfinite(list(row["auxiliary"].values())).all()
    assert set(rows[3]["gradient"]) == set(ARMS)
    assert all(g["scaled_video_lora_norm"] > 0 and g["zero_future_direct"] for g in rows[3]["gradient"].values())
    if mode == "full":
        proof = physical.read(BASE/"verified_smoke.json")
        assert rows[:SMOKE] == read_trace(Path(proof["trace"])) and result["coverage"]["unique_episodes"] == 308
    path = BASE/f"verified_{mode}.json"
    assert not path.exists()
    write(path,dict(**result,qualification_sha256=sha(out/"completed.json"),original_clean_only=True,
                    exact_matched_action_windows=True,real_auxiliary_updates=end//4))
    print("VERIFIED_NATIVE_JOINT_OBJECTIVES",mode,end,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","run","audit"))
    parser.add_argument("args",nargs="*")
    args = parser.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[args.stage](*args.args)
