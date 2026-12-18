"""Rebuild the common seed-0 wrist starting point from the released C0 policy."""
import hashlib
import json
import random

import numpy as np
import torch

from v3.checkpoint import rng
from v3.common import ROOT, digest, write
from v3.data import ExpandedWindows
from .network import WristRuntime
from .update import optimizer

SPEC = json.loads((ROOT / "protocol/wrist_base.json").read_text())
BASE = ROOT / "outputs/wrist/base"
FILE = BASE / "step_5000.pt"


class Windows(ExpandedWindows):
    """Wrist base sampler from v6. Cycle demonstrations before repeating each."""
    def spec(self, index):
        if self.split != "train":
            return super().spec(index)
        task, visit = index % 10, index // 10
        group = self.groups[task]
        ep = group[visit % len(group)]
        stage = ((visit % len(group)) + (visit // len(group))) % 3
        lo = int(ep["length"] * stage / 3)
        hi = max(lo + 1, int(ep["length"] * (stage + 1) / 3))
        frame = lo + int(digest(["v6_window", index, ep["episode_index"]])[:16], 16) % (hi - lo)
        return dict(episode_index=ep["episode_index"], frame=frame, task_index=task, split="train")


def check_order():
    data = Windows("train")
    rows = [data.spec(i) for i in range(SPEC["updates"])]
    keys = [f"episode{r['episode_index']}:frame{r['frame']}" for r in rows]
    assert len(set(keys)) == SPEC["unique_windows"]
    assert len({r["episode_index"] for r in rows}) == 308
    assert hashlib.sha256(("\n".join(keys) + "\n").encode()).hexdigest() == SPEC["sample_order_sha256"]
    return keys


def base_update(rt, item, index, opt):
    """The original v98/v99 no-teacher update. Preserve both noise seeds."""
    rt.train_mode()
    opt.zero_grad(set_to_none=True)
    features, meta = rt.action_conditioning_pass(item["current"], 100000 + index)
    assert not meta["GT_future_in_condition"]
    memories = rt.memories(features, item["current"])
    torch.manual_seed(500000 + index)
    torch.cuda.manual_seed_all(500000 + index)
    action = rt.action_loss(memories, item)
    assert torch.isfinite(action)
    (action + features[17].float().sum() * 0.).backward()
    del features, memories
    video = None
    if item["future_valid"].all():
        fm = rt.video_training_pass(item["current"], item["future_rgb"], 110000 + index)
        assert torch.isfinite(fm)
        fm.backward()
        video = float(fm.detach())
    norm = torch.nn.utils.clip_grad_norm_([p for p in rt.model.parameters() if p.requires_grad], 1.)
    assert torch.isfinite(norm)
    opt.step()
    return dict(step=index + 1, sample=item["key"], action_loss=float(action.detach()), video_loss=video)


def main():
    from wrappers.models import assert_compute_node
    assert_compute_node()
    keys = check_order()
    assert json.loads((ROOT / "alignment/v3/outputs/interface_audit/status.json").read_text())["status"] == "completed"
    BASE.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    rt = WristRuntime(BASE / "runtime")
    assert rt.c0["identity_sha256"] == SPEC["c0"] and rt.teacher is None
    params = {k: p for k, p in rt.model.named_parameters() if p.requires_grad}
    assert len(params) == 336
    initial = hashlib.sha256()
    for name, value in params.items():
        initial.update(name.encode())
        initial.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    meta = dict(initial_trainables_sha256=initial.hexdigest(),
                same_initialization_as_archive=initial.hexdigest() == SPEC["initial_trainables_sha256"])
    write(BASE / "initialization.json", meta)
    opt = optimizer(rt)
    data = Windows("train")
    first = []
    with (BASE / "updates.jsonl").open("x", buffering=1) as log:
        for i, key in enumerate(keys):
            item = data.get(i)
            assert item["key"] == key and item["split"] == "train"
            entry = base_update(rt, item, i, opt)
            log.write(json.dumps(entry) + "\n")
            if i < 16:
                first.append(entry)
            if i == 15:
                meta["same_first_16_as_archive"] = first == SPEC["first_16"]
                write(BASE / "prefix.json", meta)
                print("Archive comparison", meta, flush=True)
    coverage = data.coverage_report()
    assert coverage["unique_windows"] == SPEC["unique_windows"] and coverage["unique_episodes"] == 308
    state = dict(version="dml_wrist_base_v1", step=5000, spec=SPEC,
                 parameters={name: p.detach().cpu() for name, p in params.items()},
                 optimizer=opt.state_dict(), optimizer_parameter_names=[list(params)],
                 rng=rng(), exact_training_resume_available=True)
    tmp = FILE.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(FILE)
    write(BASE / "completed.json", dict(**meta, step=5000, sha256=hashlib.sha256(FILE.read_bytes()).hexdigest(),
                                       coverage=coverage, source="new C0 continuation"))


if __name__ == "__main__":
    main()
