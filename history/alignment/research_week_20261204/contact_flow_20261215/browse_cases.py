from joint import *
import axes
import article_v2 as a
import subprocess,shutil
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Object supervision | 逐例核对</title>
<style>
*{box-sizing:border-box}body{max-width:1180px;padding:30px;margin:auto;color:#163444;background:#fbfcfd;font:15px/1.55 Arial,"Noto Sans CJK SC",sans-serif}
h1{font-size:30px;letter-spacing:-.7px;line-height:1.15;margin:14px 0 11px}h2{font-size:20px;margin:15px 0 5px}p{margin:7px 0 16px}
small,.help,th{color:#526975;font-weight:400}small{font-size:14px}b{color:#06695c}
select,button{font:inherit;color:inherit;background:white;padding:7px 11px;border:1px solid #bacad1;border-radius:5px}button{cursor:pointer}button:hover,button[aria-pressed="true"]{background:#e4f1f0;color:#054e42}
nav,.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}nav{padding:15px 0;border-block:1px solid #d8e2e4}main{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.23fr);gap:24px}
table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #e1e7e9;padding:8px 4px;font-size:14px}td:first-child,th:first-child{text-align:left}
td.good{color:#006f5f;font-weight:bold}td.fail{color:#ac4026}svg{display:block;width:100%;border:1px solid #d2dfe1;background:white;border-radius:9px}
code{font:14px monospace;color:#40596a}label{display:inline-flex;gap:5px;align-items:center}.accent{color:#006b65;font-weight:600;font-size:13px;letter-spacing:1px}
footer{border-top:1px solid #d8e2e4;padding-top:13px;margin-top:18px}input[type=range]{flex:1;accent-color:#006f66;min-width:140px}#clock{font-variant-numeric:tabular-nums;min-width:106px}
@media(max-width:800px){main{display:block}body{padding:15px}select{max-width:100%}}
</style>
<div class="accent">LIBERO-10 · LIBERO-PLUS DEVELOPMENT &nbsp; / &nbsp; FROZEN COSMOS v184</div>
<h1>预测的物体位置如何改变手腕轨迹？</h1>
<p>24 个物理起点，每个起点都有原始画面、灯光和背景纹理三个版本。N 复用旧记录，其余四组重新执行。点击“仅 B 赢”或“仅对照赢”可以查看两个方向的变化。</p>
<nav><select id="subset" aria-label="场景"><option value="edited">灯光与纹理</option><option value="Clean">原始画面</option><option value="Light Conditions">灯光</option><option value="Background Textures">背景纹理</option><option value="all">全部</option></select>
<label>B 对比 <select id="arm" aria-label="选择对照"><option value="L">L 沿腕部方向</option><option value="C">C 等长</option><option value="A">A 腕部</option><option value="N">N 原策略</option></select></label>
<select id="pair" aria-label="配对关系"><option value="all">所有配对</option><option value="win">仅 B 赢</option><option value="loss">仅对照赢</option><option value="ok">都成功</option><option value="no">都失败</option></select>
<small id="summary"></small></nav>
<div class="row" style="margin-top:14px"><select id="case" aria-label="案例"></select><button id="prev">上一条</button><button id="next">下一条</button><span id="count"></span></div>
<div id="view"><h2 id="task"></h2>
<div class="row" id="views"></div>
<main><section><h2>同一案例的完整执行</h2><table><thead><tr><th>策略</th><th>结果</th><th>步数</th><th>首次闭爪</th><th>引导次数</th></tr></thead><tbody id="scores"></tbody></table>
<h2>首次共同干预</h2><div id="local"></div>
<p class="help">第一行用训练数据拟合的动作响应估算。后两行量的是从相同状态出发，短回放结束时的手腕 XY 位置差。直接加入只用于局部对照，未做整段任务测试。</p></section>
<section><h2>实际手腕位置 · 俯视</h2><p id="legend"></p><svg viewBox="0 0 580 393" id="plot"></svg><div class="row"><input aria-label="时间步" id="time" type="range" min="0" value="520" max="520"><span id="clock"></span><button id="early">首次干预后</button><button id="end">末步</button></div>
<small>单位为毫米，原点是初始手腕位置。圆点显示当前时刻，已经结束的轨迹停在终点。坐标轴共用相同比例。</small></section></main></div>
<footer>每个试验重新设置策略和随机数。三种画面复用物理起点，策略分歧之后的状态也会分歧。成功由环境判断。此页仅供开发分析。断网可浏览。<br><small>完整数值见 all_pairs.csv、all_trials.csv、local.csv 和 effects.csv。轨迹仅在显示时保留到 0.01 mm。</small></footer>
<script>
const DATA=__DATA__, ids=s=>document.getElementById(s), arm=()=>ids('arm').value, aliases={N:'原策略',A:'腕部',L:'沿线',C:'等长',B:'物体'}, conditions={'Clean':'原始','Light Conditions':'灯光','Background Textures':'纹理'},mark=['N','A','L','C','B'];
let row=null,pool=[]
function opt(k,v){return new Option(v,k)}
function outcome(x,a){return x.t.B.ok?(x.t[a].ok?'ok':'win'):(x.t[a].ok?'loss':'no')}
function refresh(){
let g=ids('subset').value,k=arm(),s=ids('pair').value,old=ids('case').value
let r=DATA.filter(x=>g==='all'||x.view===g||(g==='edited'&&x.view!=='Clean'))
pool=r.filter(x=>s==='all'||outcome(x,k)===s)
const num=a=>r.reduce((z,x)=>z+x.t[a].ok,0)
ids('summary').textContent='所选场景内 B '+num('B')+'/'+r.length+' · '+k+' '+num(k)+'/'+r.length+' · B 赢 '+r.filter(x=>outcome(x,k)==='win').length+'，输 '+r.filter(x=>outcome(x,k)==='loss').length
let box=ids('case');box.replaceChildren(...pool.map(x=>opt(x.id,conditions[x.view]+'  /  '+x.id+'  /  '+x.task)))
if(pool.some(x=>x.id===old))box.value=old
ids('view').hidden=!pool.length;for(let id of ['next','prev','case'])ids(id).disabled=!pool.length
if(pool.length)choose();else ids('count').textContent='该组合没有案例'
}
function choose(){
let k=arm(),idx=ids('case').selectedIndex
row=pool[idx];ids('count').textContent=(idx+1)+' / '+pool.length
ids('task').textContent=row.lang
const views=DATA.filter(v=>v.state===row.state).map(v=>{
const btn=document.createElement('button');btn.textContent=conditions[v.view]+' · B '+v.t.B.ok+' / '+k+' '+v.t[k].ok
btn.setAttribute('aria-pressed',v.id===row.id)
btn.onclick=()=>{ids('subset').value=v.view;ids('pair').value='all';refresh();ids('case').value=v.id;choose()};return btn})
ids('views').replaceChildren(...views)
ids('scores').innerHTML=mark.map(a=>{let t=row.t[a];return '<tr><td>'+a+' '+aliases[a]+'</td><td class="'+(t.ok?'good':'fail')+'">'+(t.ok?'成功':'失败')+'</td><td>'+t.n+'</td><td>'+(t.close<0?'—':t.close)+'</td><td>'+(a==='N'?'—':t.active)+'</td></tr>'}).join('')
ids('legend').innerHTML='<b>— B 物体</b> &nbsp; <strong style="color:#b34b2e">--- '+k+' '+aliases[k]+'</strong>'
let a=row.f[k]
ids('local').innerHTML=(!a?'没有可以配对的完整干预块。':'<code>步 '+a[0]+' 至 '+(a[0]+a[1])+' · B vs '+k+'</code><table>'+['请求的位移差','实际手腕位置差','直接加入时的位置差'].map((t,i)=>'<tr><td>'+t+'</td><td>'+a[i+2].toFixed(3)+' mm</td></tr>').join('')+'</table>')
ids('early').disabled=!a
let mx=Math.max(row.t.B.n,row.t[k].n);ids('time').max=mx;ids('time').value=mx;draw()
}
function draw(){
const k=arm(),both=[row.t[k].xy,row.t.B.xy],all=both.flat(),step=+ids('time').value
const b=[0,1].map(i=>{let d=all.map(v=>v[i]);return [Math.min(...d),Math.max(...d)]}),s=Math.min(465/Math.max(1,b[0][1]-b[0][0]),310/Math.max(1,b[1][1]-b[1][0]))
const x=t=>303+(t-(b[0][1]+b[0][0])/2)*s,y=t=>185-(t-(b[1][1]+b[1][0])/2)*s
const text=(x,y,t)=>'<text fill="#597180" font-size="13" text-anchor="middle" x="'+x+'" y="'+y+'">'+t+'</text>'
let z=''
for(let v=-1000;v<=1000;v+=100){
if(x(v)>53&&x(v)<558)z+='<path d="M'+x(v)+' 16v333" stroke="#e2e9ed"/>'+text(x(v),372,v)
if(y(v)>17&&y(v)<346)z+='<path d="M45 '+y(v)+'h515" stroke="#e2e9ed"/>'+text(23,y(v)+4,v)
}
z+=text(561,372,'x')+text(24,14,'y')
z+='<rect x="'+(x(0)-4)+'" y="'+(y(0)-4)+'" width="8" height="8" fill="#122e46"/>'
both.forEach((a,i)=>{let v=a.slice(0,step+1),m=v[v.length-1],color=i?'#007565':'#b34b2e'
z+='<polyline points="'+v.map(p=>x(p[0])+','+y(p[1])).join(' ')+'" fill="none" stroke-width="'+(i?2.2:3)+'" stroke="'+color+'" '+(i?'':'stroke-dasharray="5,4"')+'/><circle cx="'+x(m[0])+'" cy="'+y(m[1])+'" r="'+(i?4:6)+'" fill="'+color+'"/>'})
ids('plot').innerHTML=z;ids('clock').textContent='步 '+step+' / '+ids('time').max
}
for(let f of ['arm','subset','pair'])ids(f).onchange=refresh
ids('case').onchange=choose;ids('time').oninput=draw
ids('early').onclick=()=>{let a=row.f[arm()];ids('time').value=a[0]+a[1];draw()}
ids('end').onclick=()=>{ids('time').value=ids('time').max;draw()}
for(let [b,d] of [['prev',-1],['next',1]])ids(b).onclick=()=>{let s=ids('case');s.selectedIndex=(s.selectedIndex+pool.length+d)%pool.length;choose()}
refresh()
</script></html>"""
def build():
    check()
    confirm('transmission.json');confirm('results.json')
    t={(r['case'],r['arm']):r for r in data('all_trials.csv')}
    tr={};support={};nations={x['case']:x['first']['instruction']for x in load0('reference.json')}
    labels={'0':'two mugs','1':'mug and pudding','4':'soup and cheese','5':'soup and sauce','6':'two moka pots','7':'cheese and butter'}
    paths=db('reference.npz');w=np.array(load0('calibration.json')['w'])
    local={(r['case'],r['arm']):r for r in data('local.csv')if r['scope']=='common'and r['arm']=='B'}
    for tag in ['pilot',*map(str,range(12))]:
        for v,x in axes.streams(tag):
            tr[v['case'],v['arm']]=np.asarray(v['wrist'])
    for x in data('axes.csv'):
        if x['contrast']=='B-raw' or not int(x['available']):continue
        def length(k):return float(np.hypot(*[float(x[k+'_'+q])for q in 'xy']))
        support[x['case'],x['contrast'][-1]]=[int(x['k']),int(x['n']),*[length(s)for s in ('requested','wrist','direct')]]
    values=[]
    for r in sorted(data('all_pairs.csv'),key=lambda x:(x['task'],x['case'])):
        c=r['case'];q={};first=paths[c+'_wrist'][0,:2]
        for arm in 'NALCB':
            z=t[c,arm];path=paths[c+'_wrist']if arm=='N'else tr[c,arm]
            assert len(path)==int(z['steps'])+1 and np.array_equal(path[0,:2],first)
            q[arm]=dict(ok=int(r[arm]),n=int(z['steps']),active=int(z['active']),close=int(z['first_close']),xy=np.round(1000*(path[:,:2]-first),2).tolist())
        if c in local:
            l=local[c]
            assert int(l['k'])+int(l['n'])<=len(paths[c+'_wrist'])-1
            np.testing.assert_array_equal(paths[c+'_wrist'][:int(l['k'])+1],tr[c,'B'][:int(l['k'])+1])
            np.testing.assert_allclose(float(l['guided_mm']),float(r['BN_early']),atol=1.e-8)
            support[c,'N']=[int(l['k']),int(l['n']),*[float(l[k])for k in ('requested_mm','guided_mm','direct_mm')]]
        values.append(dict(id=c,view=r['view'],state=r['state'],task=labels[r['task']],lang=nations[c],t=q,f={a:support[c,a]for a in 'NALC'if (c,a)in support}))
    text=html.replace('__DATA__',json.dumps(values,separators=(',',':')).replace('<','\\\\u003c'))
    tests="""<script>
let cases=0;for(let a of ['L','C','A','N']){ids('arm').value=a
ids('subset').value='all';ids('pair').value='all';refresh()
for(let j=0;j<pool.length;j++){ids('case').selectedIndex=j;choose();if(!ids('early').disabled)ids('early').click();if(ids('plot').innerHTML.match(/NaN|undefined/))throw Error('plot');cases++}
for(let q of ['win','loss','ok','no']){ids('pair').value=q;refresh()}}
document.body.textContent='PASS cases '+cases
</script>"""
    home=Path(os.environ['HOME']);tmp=home/'verify.html';tmp.write_text(text.replace('</html>',tests+'</html>'))
    chrome=shutil.which('google-chrome')or shutil.which('chromium')
    raw=subprocess.run([chrome,'--headless','--disable-gpu','--no-sandbox','--disable-dev-shm-usage','--disable-background-networking','--host-resolver-rules=MAP * ~NOTFOUND','--user-data-dir='+str(home/'review-profile'),'--dump-dom',tmp.as_uri()],check=True,capture_output=True,timeout=120).stdout
    assert b'<body>PASS cases 288</body>'in raw,raw[-400:]
    put('cases.html',text)
    put('explorer.json',dict(job=job(),cases=72,pair_views=288,files=keys([Path(__file__).name,'cases.html','transmission.json','results.json'])))
    print('PASS 288 views')
if __name__=='__main__':build()
