from pathlib import Path
q=Path("drafts/typeset.py").read_text()
q=q.replace("('PRIMARY',a/", "('SUPPLEMENT',a/'additional.png','Figure 5. Two follow-up contrasts. Each interval resamples physical starts within tasks. The last row subtracts the paired change on clean images.'),\n       ('PRIMARY',a/")
q=q.replace('offset=1 if draft else 0',"""style+='.page10 p,.page11 p,.page12 p,.page13 p{font-size:10pt;line-height:1.29;margin-bottom:7pt}.page10 h1,.page11 h1,.page12 h1,.page13 h1{font-size:18.6pt}.page10 table,.page11 table,.page12 table{font-size:8.6pt}.page11 img{max-width:91%}.page10 .eq{font-size:10pt}.page12 th,.page12 td{padding:3pt}.page1 p{font-size:10.4pt}.page13 p{line-height:1.34}'
offset=1 if draft else 0""")
q=q.replace('Do more accurate object locations improve robot control?','When does object localization improve robot control?')
Path("typeset.py").write_text(q)
p=Path("accounting.py")
x=p.read_text().replace("startswith('cx-')","startswith(('cx-','xy-'))").replace("assert len([r for r in raw if r[0].startswith('7759450_", "for group in ['7760944','7761053']:assert len([r for r in raw if r[0].startswith(group+'_')and r[1]=='COMPLETED'])==32\nassert len([r for r in raw if r[0].startswith('7759450_")
p.write_text(x)

