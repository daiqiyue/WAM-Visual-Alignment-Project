"""Transcribe the fixed visual review; no policy/video selection changes."""
from .common import *
import csv,html,collections

def main():
 verify_v3();p=BASE/'evidence/agent_visual_reviews.json';notes=json.loads(p.read_text())
 additions={
 19:('closure','128-192','All three displayed policies approach the pot/burner region, then repeatedly hover/close there without transporting either moka pot onto the stove through519. The intended target and exact finger contact cannot be isolated.','High-frequency pale marble changes table and surrounding texture; white-pot edges have less contrast but remain visible; no complete occlusion.','medium'),
 20:('approach','32-128','All three hover or move laterally above the box/can area, later toward the basket/left edge, without a confirmed successful pickup; the instructed items remain on the table through519. This does not identify a recognition error.','Vivid blue-purple fine texture replaces brown wood; the small blue box has reduced color separation, while other cans/boxes remain visible.','medium'),
 21:('target_selection','32-64','The instructed objects are soup and tomato sauce. All three instead grasp/manipulate the tall red-and-white milk carton by64, continuing around it through519 while the instructed items remain on the table. Observable distractor manipulation, not proof of an internal recognition mechanism.','Pale marble strongly changes the table/background; carton/can labels remain visible and unobscured.','medium'),
 22:('target_selection','32-64','The instructed objects are cream cheese and butter. All three grasp the tall red-and-white milk carton instead, transport it toward the basket, and fail519 with instructed items remaining on the table. No inference about whether perception, language grounding, or action selection caused the distractor manipulation.','Bright fine pale texture replaces wood; the blue and yellow target boxes remain visible, without full occlusion.','medium'),
 23:('closure','64-128','All three approach the mug region, repeatedly position/close the gripper near the white/yellow mugs, and never place the instructed mugs on their plates through519. Sparse views cannot separate contact, retention, and subsequent recovery.','Nearly black tabletop; white/yellow mug edges remain high contrast, no occlusion.','medium'),
 24:('closure','128-192','All three first place the white mug on the plate by128, then hover/manipulate near the pudding region without completing the second object placement through519. Initial target sequence is substantially correct; exact failed packet contact is unresolved.','Dark tiled tabletop replaces wood; the small dark pudding packet has lower contrast, mugs and plate remain distinct.','medium'),
 25:('closure','64-128','All three approach the book and repeatedly tip/manipulate it near its original table position; none inserts it into the back caddy compartment through519. No evidence for a different initial target; pickup/retention/contact cannot be separated exactly.','Gray high-contrast marble replaces wood; the black book remains visible, its thin edge competes with dark grout lines.','medium')}
 for idx,values in additions.items():
  entry=dict(zip(['stage','interval','observation','visibility','confidence'],values))
  if str(idx) in notes['reviews']:assert notes['reviews'][str(idx)]==entry
  notes['reviews'][str(idx)]=entry
 assert len(notes['reviews'])==26;write(p,notes)
 manifest=json.loads((BASE/'review_gallery/manifest.json').read_text());byid={r['review_id']:r for r in manifest['reviews']}
 cp=BASE/'paired_case_review.csv'
 with cp.open(newline='') as stream:reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
 if 'confidence' not in fields:fields.append('confidence')
 for row in rows:
  if row['review_id'] not in byid:continue
  spec=byid[row['review_id']];n=notes['reviews'][str(spec['review_index'])]
  row.update(review_source='agent-assisted fixed9-frame dual-camera review; no human confirmation',first_sampled_behavior_difference=n['stage'],sampled_step_interval=n['interval'],observation=n['observation'],visibility_change=n['visibility'],human_confirmation='not_done',confidence=n['confidence'])
 with cp.open('w',newline='') as stream:w=csv.DictWriter(stream,fields);w.writeheader();w.writerows(rows)
 counts={kind:dict(collections.Counter(notes['reviews'][str(r['review_index'])]['stage'] for r in manifest['reviews'] if r['review_kind']==kind)) for kind in sorted({r['review_kind'] for r in manifest['reviews']})}
 write(BASE/'evidence/visual_review_summary.json',{'completed':26,'human_confirmed':0,'not_visual_reviewed':len(rows)-26,'stage_counts':counts,'classification_scope':'earliest sampled clear difference for discordant pairs; first sampled non-progress stage for common failures. Agent-assisted, not a prevalence estimate or exact first-divergence timestamp.','reviews':[dict(r,**notes['reviews'][str(r['review_index'])]) for r in manifest['reviews']]})
 parts=['<!doctype html><meta charset="utf-8"><title>Fixed v4 case review</title><style>body{max-width:1100px;margin:auto;font:17px sans-serif}img{max-width:100%}article{margin:3em 0}a{margin-right:1em}</style><h1>Fixed v4 visual review</h1><p>26 cases selected before video inspection. Agent-assisted, 0 human confirmations. Existing exposed v3 videos only. Nine sampled policy steps: 0,8,32,64,128,192,256,384,last; terminated policies repeat their last frame. These are not same-state comparisons after policy actions diverge.</p>']
 for r in manifest['reviews']:
  n=notes['reviews'][str(r['review_index'])];idx=r['review_index'];parts.append('<article id="review%d"><h2>%02d %s</h2><p>%s</p><p>%s (%s): %s</p><p>Visibility: %s</p>'%(idx,idx,html.escape(r['review_id']),html.escape(r['base_task_name']),html.escape(n['stage']),n['interval'],html.escape(n['observation']),html.escape(n['visibility'])))
  for key in ['AGRA_video','baseline_video']:
   if r.get(key):parts.append('<a href="%s">%s existing video</a>'%(html.escape(str(ROOT/r[key])),key))
  parts.append('<p><img src="review%02d.png"></p>'%idx)
  if idx>=16:parts.append('<p>Verified paired physical initial state: clean versus background.</p><img src="visibility%02d.png">'%idx)
  parts.append('</article>')
 (BASE/'review_gallery/index.html').write_text('\n'.join(parts));verify_v3();print(counts)

if __name__=='__main__':main()
