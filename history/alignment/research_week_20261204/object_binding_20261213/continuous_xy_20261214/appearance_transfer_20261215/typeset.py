from pathlib import Path
from base64 import b64encode
from os import environ
from shutil import which
from subprocess import run
from tempfile import TemporaryDirectory
import sys,mistune
a=Path(__file__).resolve().parent
draft=False;stem='study'
source=(a/'design.md').read_text()if draft else (a/(stem+'.md')).read_text()
pages=source.strip().split('\n---\n')
style="""
@page{size:Letter;margin:.73in .80in .70in}
*{box-sizing:border-box}
body{margin:0;color:#182e39;font:10.8pt/1.36 "Liberation Serif",serif}
section{break-before:page}
section:first-child{break-before:auto}
header{font:8.5pt/1.3 "Liberation Sans",sans-serif;letter-spacing:.55pt;color:#506c76;border-bottom:1px solid #96b2b8;margin-bottom:15pt;padding-bottom:7pt;text-transform:uppercase}
header span{float:right;letter-spacing:.25pt}
h1,h2,h3{font-family:"Liberation Sans",sans-serif;color:#124644;line-height:1.15;break-after:avoid}
h1{font-size:20.3pt;margin:7pt 0 13pt;letter-spacing:-.5pt}
h2{font-size:13.5pt;margin:12pt 0 7pt}
p{margin:0 0 8pt;orphans:2;widows:2}
strong{font-weight:bold;color:#123a3b}
a{color:#006f66;text-decoration:none}
table{border-collapse:collapse;width:100%;margin:9pt 0 11pt;font:9.2pt/1.24 "Liberation Sans",sans-serif}
tr{break-inside:avoid}
thead tr{background-color:#e7f1f0}
td,th{padding:4.3pt 4pt;border-bottom:1px solid #cbd9da}
td:first-child,th:first-child{text-align:left}
td:not(:first-child),th:not(:first-child){text-align:right}
figure{margin:12pt auto;break-inside:avoid}
img{width:100%;display:block}
figcaption{font:9.35pt/1.3 "Liberation Serif",serif;color:#385966;display:block;margin-top:7pt}
.eq{font:10pt/1.25 "DejaVu Sans",sans-serif;text-align:center;margin:7pt auto 10pt;padding:8pt 5pt;background:#edf5f4;color:#164543}
.page1 h1{font-size:25pt;margin-top:17pt}
.page1 .highlight{font:14pt/1.36 "Liberation Sans",sans-serif;color:#0b6261;padding:8pt 10pt;border-left:3pt solid #21847c;margin:14pt 0 14pt}

section img{margin:auto}
.page1 h1{font-size:22pt;margin:8pt 0 12pt}
.page1 p{font-size:10.5pt;line-height:1.31}
.page1 .highlight{font:12.1pt/1.33 "Liberation Sans",sans-serif;padding:6pt 10pt;margin:8pt auto 10pt}
.page1 figure{margin:9pt auto}
.page1 img{max-width:96%}
.page2 p,.page3 p,.page4 p,.page5 p,.page6 p,.page7 p,.page8 p,.page9 p,.page10 p{font-size:10.6pt;line-height:1.34;margin-bottom:8pt}
td,th{padding:3.3pt 3.1pt}
table{font-size:9.1pt}
.page3 .eq,.page7 .eq{font-family:Arial,sans-serif;font-size:10.1pt;margin:9pt auto}
.page3 p,.page4 p,.page7 p{font-size:10.3pt;line-height:1.3}
.page4 img{max-width:69%}
.page5 img{max-width:93%}
.page7 img{max-width:88%}.page7 table{margin:5pt auto}.page7 p{margin-bottom:6pt}.page1 img{max-width:92%}.page3 p{line-height:1.37}
.page4 figure,.page5 figure,.page7 figure{margin:9pt auto}
.page6 table{margin:8pt auto}
"""
style+='.page3 p,.page4 p,.page5 p{font-size:10.65pt;line-height:1.35}.page3 .eq{font:10.35pt Arial,sans-serif}.page6 img,.page7 img,.page8 img,.page9 img,.page10 img,.page11 img{max-width:94%}.page6 figure,.page7 figure,.page8 figure,.page9 figure,.page10 figure,.page11 figure{margin:8pt 0}.page11 p,.page12 p,.page13 p{font-size:10.5pt;line-height:1.34;margin-bottom:7pt}.page6 h2,.page7 h2,.page8 h2,.page9 h2,.page10 h2,.page11 h2{margin:10pt 0 6pt}.page6 table,.page7 table,.page8 table,.page9 table,.page10 table{margin:7pt 0}.page1 img{max-width:89%}.page1 h1{font-size:21.5pt}.page6 img{max-width:85%}.page6 p,.page7 p,.page8 p,.page9 p{line-height:1.31}.page6 td,.page6 th,.page7 td,.page7 th,.page8 td,.page8 th,.page9 td,.page9 th{padding:3pt}'
style+='section p{hyphens:auto}.page1 img{max-width:99%}.page1 h1{font-size:23pt}.page6 .eq{font:10.2pt "Liberation Sans"}.page10 img{max-width:84%}.page11 img{max-width:93%}.page12 img{max-width:96%}.page13 p,.page14 p,.page15 p{font-size:10.55pt;line-height:1.32}li{margin-bottom:6px}ol,ul{padding-left:21pt}'
style+='.page1 h1{font-size:21.9pt}.page17 h1{font-size:18.2pt}.eq{font-family:DejaVu Sans,Arial,sans-serif!important}.page10 td,.page10 th{padding:4pt 2pt;font-size:8.7pt}.page14 td,.page14 th{padding:4.2pt 2pt;font-size:8.8pt}'
style+='.page5 img,.page6 img,.page8 img{max-width:91%}.page5 figure,.page6 figure,.page8 figure{margin:5pt auto}.page1 h1{font-size:21pt}.page3 p{font-size:10.3pt;line-height:1.3}.page10 p{font-size:10.45pt}.page4 td,.page5 td,.page6 td{padding:3.5pt;font-size:8.8pt}.page7 th{font-size:8.75pt}'
style+='.page10 p,.page11 p,.page12 p,.page13 p{font-size:10pt;line-height:1.29;margin-bottom:7pt}.page10 h1,.page11 h1,.page12 h1,.page13 h1{font-size:18.6pt}.page10 table,.page11 table,.page12 table{font-size:8.6pt}.page11 img{max-width:91%}.page10 .eq{font-size:10pt}.page12 th,.page12 td{padding:3pt}.page1 p{font-size:10.4pt}.page13 p{line-height:1.34}'
style+='.page1 img,.page2 img,.page3 img,.page4 img,.page5 img,.page6 img,.page7 img,.page8 img{max-width:100%}.page2 img{max-width:84%}.page1 h1{font-size:21pt}section p{hyphens:none}section h1{font-size:19pt}.eq{margin:7pt auto 9pt}section td,section th{padding:3.8pt 4pt}section p{margin:0 0 7pt}.page1 figure{margin-top:13pt}.page1 img{max-width:95%}'
style+='.page4 p,.page5 p{font-size:10.4pt;line-height:1.27;margin-bottom:6pt}.page4 table,.page5 table{margin:6pt 0 7pt}.page4 td,.page4 th,.page5 td,.page5 th{padding:3.2pt}.page4 h2{margin-top:9pt}.page5 img{max-width:89%}.eq sub{font-size:75%}.page6 p{line-height:1.30}'
offset=1 if draft else 0
count=len(pages)
output=[]
for j,page in enumerate(pages,1+offset):
    html=mistune.Markdown(escape=False)(page.replace("⁻³ᐟ²","<sup>−3/2</sup>").replace("ᵀ","<sup>T</sup>"))
    for key,file,caption in [
       ('EFFECT',a/'effects.png','Figure 1. Success gap on the independent appearance test. Each interval resamples all 32 visual blocks with replacement. The final row is the prespecified primary contrast.'),
       ('NEW',a/'new_views.png','Figure 2. External observations and generated source tiles at fixed slots. Rows use the first physical start for task and block pairs (0, 0), (4, 15) and (6, 31). Only the sensor intervention leaves the wrist image unchanged.'),
       ('BLOCK',a/'blocks.png','Figure 3. Each circle denotes one or more blocks at the indicated clean and edited differences. Area indicates multiplicity. The diamond marks the mean. Above the dashed diagonal the edited gap exceeds the clean gap. Task points on the right average over all blocks.'),
       ('MATCH',a/'swap_effects.png','Figure 4. A reassignment preserves the distribution of correction vectors. Panel A tests the cost of breaking their pairing with scenes. Panel B tests how exchanged corrections perform against unmodified Kernel. All intervals are descriptive, in percentage points.')]:
        marker='<p>[['+key+']]</p>'
        if marker in html:
            path=file if file.is_file()else a/file.name
            data=b64encode(path.read_bytes()).decode()
            html=html.replace(marker,f'<figure><img src="data:image/png;base64,{data}"><figcaption>{caption}</figcaption></figure>')
    assert '[[' not in html
    output.append(f'<section class="page{j}"><header>OBJECT LOCATION SUPERVISION &nbsp; / &nbsp; RESEARCH DRAFT <span>{j:02d} &nbsp; / &nbsp; {count:02d}</span></header>{html}</section>')
s='<!doctype html><html lang="en"><meta charset="utf-8"><title>Does better localization improve control under visual changes?</title><style>'+style+'</style><body>'+''.join(output)+'</body></html>'
file=a/(stem+'.html');file.write_text(s)
pdf=a/(stem+'.pdf')
with TemporaryDirectory(prefix='wrist-export-')as td:
    base=Path(td)
    run([which('google-chrome')or which('chromium'),'--headless','--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--host-resolver-rules=MAP * ~NOTFOUND','--no-pdf-header-footer',f'--user-data-dir={base/"profile"}',f'--print-to-pdf={pdf}',file.as_uri()],check=True,capture_output=True,timeout=60,env={**environ,'XDG_DATA_HOME':str(base/'data'),'XDG_CONFIG_HOME':str(base/'config'),'XDG_CACHE_HOME':str(base/'cache')})
    pg=run(['pdftotext','-layout',str(pdf),'-'],capture_output=True,check=True).stdout.decode().split('\f')[:-1]
    print([(j+1,len(t),t.strip()[:24],t.strip()[-34:])for j,t in enumerate(pg)])
    print('Figures',s.count('<figure>'),'tables',s.count('<table>'))
    assert len(pg)==len(pages)==(4 if draft else count)
    assert all('RESEARCH DRAFT'in t for t in pg)
