# Fixed-checkpoint comparison across four Long evaluation panels

The readback verifies 780 matched policy comparisons with the same order-zero v184 checkpoint. No case ID, raw initialization hash or post-warmup physics hash appears in two panels. The panels cover 200 distinct raw physics initializations, which repeat across different perturbation conditions within a panel. Each policy pair shares the same rendered and physical starting observation. Local policy updates and fitting used only the original clean LIBERO-10 split. The published initializer had seen `libero_all`. No new rollout or training was performed for this readback. [Paired case records and source hashes](four_panel_readback.json)

| Panel | Clean, native / router | Six visual and physical OOD categories, native / router | Paired change | Router gap to its clean score |
| --- | ---: | ---: | ---: | ---: |
| A | 20/20 / 19/20 | 76/120 / 88/120 | +10.0 pp | 21.7 pp |
| B | 19/20 / 19/20 | 78/120 / 100/120 | +18.3 pp | 11.7 pp |
| C | 38/40 / 38/40 | 131/240 / 170/240 | +16.3 pp | 24.2 pp |
| D | 20/20 / 20/20 | 71/120 / 88/120 | +14.2 pp | 26.7 pp |
| **Pooled** | **97/100 / 96/100** | **356/600 / 446/600** | **+15.0 pp** | **21.7 pp** |

The pooled six-category success rate rose from **59.3% to 74.3%**, with 149 paired gains and 59 losses. The descriptive 95% interval over ten-task resampling is **+7.3 to +23.5 pp**. The scene router's **21.7 pp** clean gap has a descriptive interval of **13.2 to 30.7 pp**. The largest two repeated improvements were background texture (18/100 to 73/100) and sensor noise (61/100 to 82/100). Object layout declined from 92/100 to 80/100. Camera viewpoints improved from 39/100 to 59/100, with a descriptive interval of −1.0 to +42.0 pp. [Per-category task intervals](four_panel_readback.json) · [Panel comparison figure with 95% task intervals](four_panel_effects.pdf)

All observed OOD conditions combined yield 435/680 native and 525/680 router. This denominator includes 80 language trials from B, C and D. A does not contain language trials. The six-category comparison gives each perturbation the same denominator. All four panels use the same checkpoint and ten tasks, so this readback describes replication across held-out starts. Independent training-order evidence remains in A and B. C contributes twice as many starts per category as each of the other panels. [Three-order comparison](completed_panel_evidence/verified.json) · [Panel C](broad_panel_evidence/findings.md) · [Panel D](../grasp_frame/independent_findings.md)
