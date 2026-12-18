"""Pair completed native-interface development results on the same case IDs."""

from collections import Counter

from v224_pose_surface_prior.paired_progress import ANCHOR, IDENTITY, NATIVE, ROOT, load_proofs, now, read, sha, write


ALIGNMENT = ROOT / "alignment"
RUNS = {
    "native15k": (NATIVE, "v184"),
    "pose_prior": (ALIGNMENT/"v224_pose_surface_prior"/"development","v184"),
    "attention_residual": (ALIGNMENT/"v226_anchored_workspace_attention"/"development","v184"),
    "bilateral_contact": (ALIGNMENT/"v216_contact_direct"/"development"/"bilateral_contact","native15k"),
    "single_reader_surface": (ALIGNMENT/"v221_surface_consistency"/"development","native15k"),
    "all_reader_surface": (ALIGNMENT/"v223_all_reader_surface"/"development","native15k"),
}
CATEGORIES = ("clean", "plus", "Light Conditions", "Background Textures", "Sensor Noise")


def metrics(rows):
    output = {}
    for category in CATEGORIES:
        match = [r for r in rows if category in (r["suite"],r["category"])]
        if not match:
            continue
        flips = Counter((r["reference_success"],r["candidate_success"]) for r in match)
        output[category] = dict(cases=len(match),reference=sum(r["reference_success"] for r in match),
                                candidate=sum(r["candidate_success"] for r in match),
                                gains=flips[0,1],regressions=flips[1,0])
    return output


def run():
    old = read(ANCHOR)
    assert old["complete_protocol"]
    canonical = old["rows"]
    keys = [r["case_id"] for r in canonical]
    outcomes = {"v184": {r["case_id"]:dict(r,success=r["candidate"]) for r in canonical}}
    samples, sources = {}, {str(ANCHOR):sha(ANCHOR)}
    for arm,(directory,reference) in RUNS.items():
        tested,plan,verified = load_proofs(directory)
        assert plan["protocol"] == old["protocol"] and plan["cases"] == keys
        assert set(tested) == set(keys[:len(tested)])
        outcomes[arm] = tested
        sources.update(verified)
        ref = outcomes[reference]
        rows = []
        for c in canonical:
            key = c["case_id"]
            if key not in tested or key not in ref:
                continue
            a,b = tested[key],ref[key]
            assert all(c[field] == a[field] == b[field] for field in IDENTITY)
            rows.append(dict({field:c[field] for field in IDENTITY},reference_success=b["success"],
                             candidate_success=a["success"],candidate_steps=a["steps"]))
        samples[arm] = dict(comparator=reference,accepted_shard_trials=len(tested),
                            checkpoint=plan["point"]["receipt"]["sha256"],metrics=metrics(rows),rows=rows)
    sig = "_".join(str(len(outcomes[k])) for k in RUNS)
    out = ALIGNMENT/"reports"/f"verified_native784_prefix_{sig}_20261121.json"
    if not out.exists():
        write(out,dict(utc=now(),protocol=old["protocol"],scope="exposed fixed development cases",
                       samples=samples,source_sha256=sources))
    print(out,flush=True)
    for name,s in samples.items():
        print(name,s["comparator"],s["metrics"],flush=True)


if __name__ == "__main__":
    run()
