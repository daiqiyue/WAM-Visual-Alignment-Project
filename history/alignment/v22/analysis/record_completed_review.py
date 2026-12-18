"""Record actual AI inspections performed in conversation; no model execution."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
notes = {
0: "All3 succeed on groceries/basket task. Weighted takes257, uniform248, augmentation256 steps; no added success.",
1: "New weighted failure520 versus both controls successful. At256/384 weighted can remains on table; last frame shows a late can grasp near basket, insufficient to establish complete task. Sparse frames do not establish exact grasp/contact cause.",
2: "New weighted failure520 versus both controls successful. Wrist view shows can grasp/transport and can still close to gripper away from completed basket placement at late frames; external is strongly blurred. Exact contact/sequence failure unknown.",
3: "All3 succeed on cream-cheese/butter basket task; different transport/completion times retained.",
4: "All3 succeed on same groceries task with changed background. Basket contents visible in late wrist frames.",
5: "All3 succeed under radial/zoom-like external blur; wrist shows groceries placed in basket. No general inference from similar sparse trajectories.",
6: "All3 succeed on burner/moka task; burner visibly red by128 and moka reaches it in last sampled frame.",
7: "All3 succeed with mottled background; red burner and moka transfer visible.",
8: "All3 succeed under external blur; red burner and moka transfer visible through wrist view.",
9: "All3 succeed on bowl/drawer task; bowl transport and later drawer interaction visible.",
10: "All3 succeed with grey changed background; bowl/drawer interaction visible in sampled frames.",
11: "All3 succeed with washed-out external image; bowl/drawer interaction visible through wrist frames.",
12: "All3 succeed on two-mug placement task; white mug on plate and yellow mug carried left in sampled frames.",
13: "All3 succeed with black changed background; two-mug placements visible. No weighted gain over uniform.",
14: "Both Memory arms fail520, augmentation succeeds282 under heavy external fog. Uniform later contacts/tips red distractor mug. Weighted later revisits yellow mug; white mug appears near plate. Exact missing simulator subcondition unverified.",
15: "All3 succeed placing black book in caddy under light condition.",
16: "All3 succeed placing black book in caddy with brick background.",
17: "All3 succeed placing black book in caddy despite external radial blur.",
18: "New weighted failure520 versus both controls successful. White mug reaches plate by128; weighted remains around pudding packages256/384/519 without completing transfer. Sparse frames do not identify why pickup/placement stalls.",
19: "All3 fail520 with blue/purple background. Mug reaches plate; later repeated package-area interaction without task completion. No alignment-only rescue.",
20: "All3 succeed under heavy external fog; white mug on plate and pudding transport visible in wrist view. Weighted finishes277 versus256/264, not an independent latency benchmark.",
21: "All3 succeed soup/cream-cheese basket task; sampled transport differs but no success difference.",
22: "All3 fail520 with blue/purple background. Robot visibly moves/lifts basket instead of completing groceries placement. Exact goal predicate unverified.",
23: "Both Memory arms fail520, augmentation succeeds296 under heavy external fog. Cream-cheese package reaches/approaches basket in late wrist frames but full goal remains false; exact missing ingredient/contact condition unknown.",
24: "All3 succeed putting two moka on stove; augmentation takes461, uniform347, weighted345. Sparse stages show two transfers, no additional success.",
25: "Both Memory arms succeed versus augmentation failure520 on orange background. Augmentation leaves second moka on table late; both Memory arms transfer it to stove. Weighted does not add a gain over uniform.",
26: "All3 succeed two-moka task under fog. Weighted takes474 versus399/387; no conclusion about general speed from one case.",
27: "All3 fail520 mug/microwave task under light condition. Yellow mug is lifted/held near microwave front; no completed insertion/closure visible. Exact collision/contact cause unknown.",
28: "All3 fail520 with bright white background. Yellow mug remains at or near grasp region through sampled frames; no completed microwave insertion. No new weighted rescue.",
29: "All3 fail520 under external distortion. Later wrist images show displaced mug(s), microwave/door and gripper interaction without full task completion; exact failure contact unknown.",
}
assert set(notes) == set(range(30))
rows = list(csv.DictReader((HERE / 'video_figures.csv').open()))
by_id = {r['case_id']: r for r in rows}
assert len(by_id) == 40
now = datetime.now(timezone.utc).isoformat()
for start in range(0, 30, 5):
    cases = [by_id[f'plus_case{i:03d}'] for i in range(start, start + 5)]
    for r in cases:
        assert hashlib.sha256(Path(r['figure']).read_bytes()).hexdigest() == r['sha256']
    p = HERE / 'review_batches' / f'batch{start//5+3:02d}.json'
    assert not p.exists(), p
    p.write_text(json.dumps(dict(reviewed_UTC=now, reviewer='Codex AI actual sparse image inspection',
        cases=cases, observations={f'plus_case{i:03d}':notes[i] for i in range(start,start+5)},
        human_reviews=0, full_video_playback=0, new_rollouts=0), indent=2) + '\n')
all_notes = {}
for p in sorted((HERE / 'review_batches').glob('batch*.json')):
    d = json.loads(p.read_text())
    assert not set(all_notes).intersection(d['observations'])
    all_notes.update(d['observations'])
assert set(all_notes) == set(by_id)
for r in rows:
    assert hashlib.sha256(Path(r['figure']).read_bytes()).hexdigest() == r['sha256']
    r['AI_sparse_frame_observation'] = all_notes[r['case_id']]
with (HERE / 'AI_frame_observations.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
out = dict(status='completed_actual_AI_sparse_frame_inspection_all40_unfiltered', checked_UTC=now,
    reviewed_cases=40, source_videos=120, new_policy_rollouts=0, human_reviews=0, full_video_playback=0,
    cases=[{k:r[k] for k in ['case_id','figure','sha256']} for r in rows],
    frame_rule='0,128,256,384,last stored pre-action; posttermination blank; last not guaranteed terminal',
    limits='Simulator metadata defines success. Same start/RNG rules, later states diverge. Sparse images cannot establish exact contacts or causal representation mechanisms.',
    weighted_vs_uniform_OOD=dict(gains=[], losses=['plus_case001','plus_case002','plus_case018']),
    conclusion='Actual additional failures agree with strict metadata; no visible basis for success-dependent reruns or interface repairs. Weight temporal imbalance is a training diagnostic, not proven cause of these failures.',
    goal_achieved=False)
(HERE / 'AI_frame_review.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps({k:v for k,v in out.items() if k!='cases'}, indent=2))
