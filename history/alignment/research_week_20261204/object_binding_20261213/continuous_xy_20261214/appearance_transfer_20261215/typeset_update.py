from pathlib import Path
D=Path.cwd()
s=(D.parent/'typeset.py').read_text()
s=s[:s.index("       ('SUPPLEMENT'")]+"""       ('EFFECT',a/'effects.png','Figure 1. Success gap on the independent appearance test. Each interval resamples all 32 visual blocks with replacement. The final row is the prespecified primary contrast.'),
       ('NEW',a/'new_views.png','Figure 2. External observations and generated source tiles at fixed slots. Rows use the first physical start for task and block pairs (0, 0), (4, 15) and (6, 31). Only the sensor intervention leaves the wrist image unchanged.'),
       ('BLOCK',a/'blocks.png','Figure 3. Each circle denotes one or more blocks at the indicated clean and edited differences. Area indicates multiplicity. The diamond marks the mean. Above the dashed diagonal the edited gap exceeds the clean gap. Task points on the right average over all blocks.'),
       ('MATCH',a/'swap_effects.png','Figure 4. A reassignment preserves the distribution of correction vectors. Panel A tests the cost of breaking their pairing with scenes. Panel B tests how exchanged corrections perform against unmodified Kernel. All intervals are descriptive, in percentage points.'),
"""+s[s.index("        marker=")-8:]
# Keep the closing list on the original for-loop and avoid splitting captions.
s=s[:s.index("       ('MATCH'")]+s[s.index("       ('MATCH'"):s.index("in percentage points.'),",s.index("       ('MATCH'"))]+"""in percentage points.')]:
"""+s[s.index("        marker="):]
s=s.replace('When does object localization improve robot control?', 'Does better localization improve control under visual changes?')
s=s.replace("offset=1 if draft", """style+='.page1 img,.page2 img,.page3 img,.page4 img,.page5 img,.page6 img,.page7 img,.page8 img{max-width:100%}.page2 img{max-width:84%}.page1 h1{font-size:21pt}section p{hyphens:none}section h1{font-size:19pt}.eq{margin:7pt auto 9pt}section td,section th{padding:3.8pt 4pt}section p{margin:0 0 7pt}.page1 figure{margin-top:13pt}.page1 img{max-width:95%}'
offset=1 if draft""")
compile(s,'typeset.py','exec')
(D/'typeset.py').write_text(s)

