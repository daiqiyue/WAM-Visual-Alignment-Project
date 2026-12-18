# Five background-texture outcome flips in the first 60 Plus cases

This review covers every background-texture outcome flip at the fixed 60-case boundary. It uses four saved frames per rollout and the complete executed gripper-command array. The frame panels preserve the original paired camera views. The cases are paired only at their initial conditions. The observations describe visible progress and commanded closure, without inferring contact forces, object grasp state or the cause of simulator success.

| Case | Visible difference |
|---|---|
| [plus_t01_c1_v0_i07](plus_t01_c1_v0_i07.png) | The successful native rollout reaches the basket with both visible packages by the last frame. The waypoint arm remains near the initial blue package. Its only sustained closure is four steps, while the native arm also issues later, longer closures. |
| [plus_t01_c1_v0_i08](plus_t01_c1_v0_i08.png) | Both runs initially interact with the blue package and reach the red package area. The successful native final frame shows the red package in the basket. The waypoint final frame shows the hand below the red package area and the red package remains on the table. The early sustained-close event is present on both runs. |
| [plus_t02_c1_v1_i07](plus_t02_c1_v1_i07.png) | The burner illuminates in both runs. The native final frame shows the moka pot over the burner. The waypoint final frame shows the pot near its original spot even though the policy issued a later sustained closure. |
| [plus_t03_c1_v0_i07](plus_t03_c1_v0_i07.png) | The two first sustained grip commands start at the same recorded step. Both progress to the drawer area, and the waypoint terminal frame shows the drawer closed while the native frame still shows an opening. |
| [plus_t03_c1_v0_i08](plus_t03_c1_v0_i08.png) | First sustained commands start one step apart. The waypoint terminal frame again shows a more closed drawer, while the native arm remains by the drawer at the time limit. |

These five examples include incomplete acquisition, transfer after initial progress and final drawer closure. Their diversity narrows the interpretation of a single gripper-event auxiliary target on background failures. The review does not establish the prevalence of these phases across all cases or explain how the representation changed. [Frame, action and source manifest](manifest.json)
