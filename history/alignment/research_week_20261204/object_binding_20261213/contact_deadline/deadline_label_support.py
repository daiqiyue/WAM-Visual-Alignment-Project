"""Audit a genuinely budget-conditioned supervision target on frozen clean labels."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
WINDOW_CAP = 12
COMMAND_CAP = .4


def load(name):
    path = HERE/name
    raw = path.read_bytes()
    return json.loads(raw),sha256(raw).hexdigest()


def support():
    geometry,g_hash = load("clean_support.json")
    motion,m_hash = load("clean_motion.json")
    alpha = {row["task"]:row["coefficient_m_per_unit"]
             for row in motion["comparisons"] if row["horizon"] == 8}
    assert set(alpha)=={0,1} and motion["fit_task_is_excluded"]
    counts = defaultdict(Counter)
    rows = []
    for g in geometry["rows"]:
        lead,task = g["lead"],g["task"]
        empirical_motion_budget_cm = 100 * alpha[task] * COMMAND_CAP * min(lead,WINDOW_CAP)
        empirical_radius = g["radius_cm"]
        needs_cm = g["live_required_cm"]
        predicted_eligible = needs_cm <= empirical_radius+empirical_motion_budget_cm
        zero_budget_eligible = needs_cm <= empirical_radius
        prior_would_qualify = g["nominal_required_cm"] <= empirical_radius+empirical_motion_budget_cm
        counter = counts[(g["split"],lead)]
        counter["episodes"] += 1
        counter["in_band_plus_command_budget"] += predicted_eligible
        counter["in_band_at_current_position"] += zero_budget_eligible
        counter["different_with_plate_prior"] += predicted_eligible != prior_would_qualify
        rows.append(dict(split=g["split"],episode=g["episode"],task=task,lead=lead,
                         radius_cm=empirical_radius,budget_cm=empirical_motion_budget_cm,
                         true_required_cm=needs_cm,nominal_required_cm=g["nominal_required_cm"],
                         qualifies=predicted_eligible,plate_prior_qualifies=prior_would_qualify))
    return dict(inputs={"clean_support.json":g_hash,"clean_motion.json":m_hash},
                target_scope="empirical command-response proxy, not observed recovery",
                cap_actions=WINDOW_CAP,max_residual_norm=COMMAND_CAP,
                summary=[dict(split=split,lead=lead,**n) for (split,lead),n in sorted(counts.items())],
                rows=rows)


if __name__ == "__main__":
    result = support()
    with (HERE/"deadline_label_support.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result["summary"],indent=2))
