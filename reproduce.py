"""Recompute the report tables from recorded trials. Python 3.10+, standard library."""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROTOCOL = ROOT / "experiments/protocol"
CATEGORIES = ("Light Conditions", "Background Textures", "Sensor Noise")
ARMS = {"agra_cosmos": "AGRA", "continued_baseline": "Continued",
        "frozen_video_baseline": "Frozen", "svam_cosmos": "S-VAM",
        "svam_structure_control": "Fusion control", "robustwam_cosmos": "Robust-WAM",
        "robustwam_query_control": "Query control"}
PAIRS = [("agra_cosmos", "continued_baseline"), ("agra_cosmos", "frozen_video_baseline"),
         ("svam_cosmos", "svam_structure_control"), ("robustwam_cosmos", "robustwam_query_control")]


def check(test, message):
    if not test:
        raise ValueError(message)


def read(name):
    with (DATA / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def config(name):
    return json.loads((PROTOCOL / (name + ".json")).read_text())


def verify():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest,
              f"Input changed: {name}")


def save(out, name, rows):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def result(x):
    check(x in ("0", "1"), "Missing or invalid outcome")
    return int(x)


def compare(title, base, candidate, keys):
    n = len(keys)
    wins = sum(candidate[k] > base[k] for k in keys)
    losses = sum(candidate[k] < base[k] for k in keys)
    left, right = [sum(m[k] for k in keys) for m in (base, candidate)]
    diff = 100 * (right - left) / n
    print(f"  {title:30} {left:3}/{n} -> {right:3}/{n}   {diff:+5.1f} pp")
    return dict(comparison=title, n=n, base=left, method=right, base_pct=round(100 * left/n, 3),
                method_pct=round(100 * right/n, 3), delta_pp=round(diff, 3),
                recovered=wins, regressed=losses)


def breakdown(out, trials, plan, seeds):
    """Verify the whole archive, including C0 and both clean splits."""
    expected = {(r["base_task_name"], "init" + str(r["init_state_id"])):
                ("clean_paired" if r["init_state_id"] == 0 else "clean_new", "clean")
                for r in plan["clean"]}
    expected.update({(r["base_task_name"], str(r["id"])): ("plus", r["category"])
                     for r in plan["plus"]})
    by_model = defaultdict(dict)
    for r in trials:
        model = (r["method"], r["training_seed"])
        key = (r["base_task_name"], r["variant"])
        check(expected.get(key) == (r["split"], r["category"]) and
              key not in by_model[model] and r["reset_verified"] == "True",
              f"Unexpected trial {model} {key}")
        by_model[model][key] = result(r["success"])
    labels = {"C0_reference": "C0", **ARMS}
    units = {(m, str(seed)) for m in ARMS for seed in seeds} | {("C0_reference", "")}
    check(set(by_model) == units and len(expected) == 149 and
          all(set(v) == set(expected) for v in by_model.values()), "Incomplete matrix")
    rows = []
    for m, label in labels.items():
        for group in ("clean_new", "clean_paired", "clean", *CATEGORIES, "plus"):
            vals = [value for (method, _), cases in by_model.items() if method == m
                    for case, value in cases.items() if group in expected[case]]
            rows.append(dict(method=label, group=group, successes=sum(vals),
                             trials=len(vals), percent=round(100 * mean(vals), 3)))
    save(out, "breakdown", rows)


def formal(out):
    cfg = config("formal_config_v3")
    plan = config("final_protocol_v3")
    check(set(cfg["methods"]) == set(ARMS) and cfg["final_protocol"] == plan["identity_sha256"],
          "Wrong method set or protocol")
    cases = {str(r["id"]): (r["base_task_name"], r["category"]) for r in plan["plus"]}
    check(Counter(cat for _, cat in cases.values()) == dict(zip(CATEGORIES, (29, 30, 30))),
          "Expected 89 distinct LIBERO-Plus cases")
    seeds = cfg["training_seeds"]
    keys = [(s, v) for s in seeds for v in cases]
    scores = {m: {} for m in ARMS}
    trials = read("formal_by_case_v3.csv")
    breakdown(out, trials, plan, seeds)
    check(len(trials) == 3278, "Incomplete formal archive")
    for r in trials:
        if r["split"] != "plus" or r["method"] == "C0_reference":
            continue
        m, v = r["method"], r["variant"]
        k = (int(r["training_seed"]), v)
        check(k not in scores[m] and cases[v] == (r["base_task_name"], r["category"])
              and r["reset_verified"] == "True", f"Invalid or duplicate trial {m} {k}")
        scores[m][k] = result(r["success"])
    check(all(set(x) == set(keys) for x in scores.values()), "Unpaired methods or seeds")
    print("Formal OOD, three training seeds on the same 89 cases")
    rows = [compare(f"{ARMS[b]} to {ARMS[a]}", scores[b], scores[a], keys) for a, b in PAIRS]
    save(out, "formal", rows)
    save(out, "by_seed", [dict(method=ARMS[m], seed=s, n=len(cases),
                               successes=sum(model[s, v] for v in cases))
                          for m, model in scores.items() for s in seeds])
    # Recreate the original bootstrap order, including both secondary comparisons.
    rng = random.Random(911)
    intervals = []
    tasks = sorted({t for t, c in cases.values()})
    for ref in read("formal_paired_differences_v3.csv"):
        a, b = ref["method"], ref["baseline"]
        cells = defaultdict(list)
        for s, v in keys:
            t, c = cases[v]
            cells[t, c, s].append(scores[a][s, v] - scores[b][s, v])
        by_task = [mean(mean(cells[t, c, s]) for s in seeds for c in CATEGORIES) for t in tasks]
        draws = sorted(sum(rng.choices(by_task, k=10))/10 for _ in range(10000))
        values = (mean(by_task), draws[249], draws[9749])
        fields = ("Plus_macro_difference", "conditional_task_bootstrap_low95",
                  "conditional_task_bootstrap_high95")
        check(all(math.isclose(val, float(ref[f]), abs_tol=1e-12) for val, f in zip(values, fields)),
              f"Bootstrap mismatch for {a} and {b}")
        if (a, b) in PAIRS:
            intervals.append(dict(method=ARMS[a], control=ARMS[b],
                                  macro_pp=100*values[0], low_pp=100*values[1], high_pp=100*values[2]))
    check(len(intervals) == 4, "Incomplete control pairs")
    save(out, "task_macro_intervals", intervals)


def ablation(out):
    plan = config("svam_ablation")
    cases = {x["case_id"]: x for x in plan["cases"]}
    models = {r["mode"]: r["sha256"] for r in config("formal_training_complete_v3")["models"]
              if r["training_seed"] == 0 and r["mode"].startswith("svam_")}
    tests = ["native", "repeat_predicted_current", "reverse_future_time"]
    scores = {(m, c): {} for m in models for c in tests}
    initial = {}
    for r in read("svam_ablation.csv"):
        m, k, c = r["mode"], r["case_id"], r["condition"]
        group = scores[m, c]
        spec = cases[k]["spec"]
        state = r["initial_state_sha256"]
        check(k not in group and r["training_seed"] == "0" and r["action_updates"] == "5000"
              and r["pairing_verified"] == "True" and models[m] == r["checkpoint_sha256"]
              and r["plan_identity"] == plan["identity_sha256"] and len(state) == 64
              and initial.setdefault(k, state) == state and cases[k]["suite"] == r["suite"]
              and spec["base_task_name"] == r["base_task_name"]
              and r["variant"] == str(spec.get("id", "init0")), f"Bad S-VAM pairing {m} {c} {k}")
        group[k] = result(r["success"])
    check(len(cases) == 20 and all(set(s) == set(cases) for s in scores.values()), "Missing trial")
    print("S-VAM development, seed 0")
    rows = []
    for m in models:
        for suite in ("clean", "plus"):
            keys = [k for k in cases if cases[k]["suite"] == suite]
            check(len(keys) == 10, "Wrong development subset")
            for c in tests:
                n = sum(scores[m, c][k] for k in keys)
                rows.append(dict(model=ARMS[m], suite=suite, condition=c, successes=n, n=len(keys)))
                if m == "svam_cosmos":
                    print(f"  {suite:6} {c:27} {n:2}/{len(keys)}")
    save(out, "svam_ablation", rows)
    curves = [r for r in read("svam_learning.csv") if r["split"] == "validation"]
    check(len(curves) == len({(r["seed"], r["step"]) for r in curves}) == 53,
          "Incorrect S-VAM measurements")
    save(out, "svam_validation", curves)
    return curves


def wrist(out):
    pairs = read("wrist_pairs.csv")
    check([r["case_id"] for r in pairs] == config("wrist")["cases"]
          and len({r["case_id"] for r in pairs}) == 140, "Wrist case order or count changed")
    for row, case in zip(pairs, config("wrist_cases"), strict=True):
        spec = case["spec"]
        check(row["case_id"] == case["case_id"] and row["suite"] == case["suite"]
              and int(row["policy_seed"]) == spec["policy_seed"]
              and int(row["init_state_id"]) == spec["init_state_id"]
              and row["perturbation"] == spec.get("name", "clean"), "Mismatched wrist scenario")
    check(Counter(r["category"] for r in pairs) == {"Clean": 20, **dict.fromkeys(CATEGORIES, 40)},
          "Wrong wrist categories")
    base, method = [{r["case_id"]: result(r[arm]) for r in pairs} for arm in ("native", "candidate")]
    print("Wrist development, matched 10k control to localization")
    rows = []
    for cat in ("Clean", *CATEGORIES, "OOD total"):
        keys = [r["case_id"] for r in pairs
                if (r["suite"] == "plus" if cat == "OOD total" else r["category"] == cat)]
        rows.append(compare(cat, base, method, keys))
    save(out, "wrist", rows)
    print(f"  OOD recoveries {rows[-1]['recovered']}, regressions {rows[-1]['regressed']}")


def plot(out, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    for ax, name in zip(axes, ("semantic", "geometry")):
        for seed, style in enumerate(("-", "--", ":")):
            rows = sorted((r for r in curves if int(r["seed"]) == seed), key=lambda r: int(r["step"]))
            ax.plot([int(r["step"]) for r in rows], [float(r[name+"_future_mse"]) for r in rows],
                    style, marker="o", markersize=2.5, color="black", label=f"Seed {seed}")
        ax.set(title=name.capitalize(), xlabel="Decoupler updates", ylabel="Validation future MSE")
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(frameon=False)
    fig.savefig(out / "svam_validation.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--plot", action="store_true", help="Also plot validation MSE with matplotlib")
    args = parser.parse_args()
    verify()
    args.out.mkdir(parents=True, exist_ok=True)
    formal(args.out)
    curves = ablation(args.out)
    wrist(args.out)
    if args.plot:
        plot(args.out, curves)
    print(f"Tables saved in {args.out}")


if __name__ == "__main__":
    main()
