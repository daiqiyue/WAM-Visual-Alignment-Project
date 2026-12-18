function projectSites(options, target, tolerance=1e-10) {
  // options[s][j] is the flat packet XY contribution of candidate j for site s.
  // Coordinates are in mm. Fixed sites and the initial wrist cancel.
  const dot = (a,b) => a.reduce((v,x,k) => v+x*b[k],0);
  const add = (a,b,c=1) => a.map((v,k) => v+c*b[k]);
  const combine = (p) => options.reduce((sum,cs,s) =>
    cs.reduce((r,v,i) => add(r,v,p[s][i]),sum),target.map(()=>0));
  const keys = options.map(o => o.map((_,i) => i));
  if(!options.length || !target.length || target.length%2 ||
     !target.every(Number.isFinite) || options.some(v=>v.length!==3 ||
     v.some(c=>c.length!==target.length || !c.every(Number.isFinite)))) throw Error('input');
  let best=null, checked=0;
  function solve(faces) {
    const p=keys.map((ar,s) => ar.map(i => +(i===faces[s][0])));
    const b=add(target,combine(p),-1);
    // Reorthogonalized QR of the affine basis of the face.
    const q=[],cols=[],r=[];
    for(const [s,ids] of faces.entries()) for(const j of ids.slice(1)) {
      let v=add(options[s][j],options[s][ids[0]],-1);
      let rr=q.map(()=>0);
      const original=Math.sqrt(dot(v,v));
      for(let h=0;h<2;h++) for(let k=0;k<q.length;k++){
        let f=dot(v,q[k]); rr[k]+=f; v=add(v,q[k],-f)
      }
      const norm=Math.sqrt(dot(v,v));
      if(norm<=1e-12*Math.max(original,1))return;
      cols.push([s,j]);q.push(v.map(x=>x/norm));r.push([...rr,norm]);
    }
    const z=q.map(v=>dot(v,b));
    for(let k=z.length-1;k>=0;k--){
      for(let j=k+1;j<z.length;j++)z[k]-=z[j]*r[j][k];
      z[k]/=r[k][k];
      let [s,i]=cols[k]; p[s][i]=z[k];p[s][faces[s][0]]-=z[k];
    }
    if(p.some(v=>v.some(u=>u < -tolerance)))return;
    for(let v of p){
      let denom=v.reduce((z,u)=>z+Math.max(0,u),0);
      for(let j=0;j<v.length;j++)v[j]=Math.max(v[j],0)/denom;
    }
    const pred=combine(p),err=add(pred,target,-1),scale=2/target.length;
    let loss=scale*dot(err,err);
    checked++;
    if(best && loss>=best.loss)return;
    // Explicit lower bound on the true global optimum, valid on every simplex.
    const gap=2*scale*options.reduce((acc,cs,s)=>{
      let d=cs.map(v=>dot(v,err));
      return acc+d.reduce((tot,x,j)=>tot+p[s][j]*x,0)-Math.min(...d);
    },0);
    best={p,pred,loss,gap:Math.max(0,gap),lb:Math.max(0,loss-Math.max(0,gap))};
  }
  function recurse(faces){
    if(faces.length===options.length)return solve(faces);
    for(let bits=7;bits>0;--bits){
      recurse(faces.concat([keys[faces.length].filter(i=>bits&(1<<i))]));
      if(best && best.gap<=tolerance)return
    }
  }
  recurse([]);
  if(!best || !Number.isFinite(best.loss+best.gap) || best.gap>Math.max(tolerance,1e-8))throw Error('uncertified');
  return {...best,checked};
}
function makePlan(sites,W,heads,target){
  function trajectory(ids,x){
    return W.flatMap(row=>[0,1].map(k=>ids.reduce((v,i)=>v+row[i]*x[i][k],0)))
  }
  const options=sites.map(ids=>heads.map(h=>trajectory(ids,h)));
  return [options,trajectory(sites.flat(),target)]
}
const run=(P,compose)=>{
let state=20261215
const rng=()=>((state=Math.imul(1664525,state)+1013904223>>>0)/4294967296);
const span=(n,w=1)=>Array.from({length:n},()=>w*(2*rng()-1))
const dot=(a,b)=>a.reduce((v,d,i)=>v+d*b[i],0);
const minus=(a,b)=>a.map((x,j)=>x-b[j]);
const norm2=v=>dot(v,v);
const assert=(c,m)=>{if(!c)throw Error(m)};
let out={cases:0,cert:0,certError:0,feas:0,worstConvexLoss:0,weightErr:0,permuted:0,vertices:0,worstBound:0,worstProjection:0};
for(let trial=0;trial<90;trial++){
  let n=3+(trial%3===0);
  let paired=trial%3===2,points=n+Number(paired);
  const sites=Array.from({length:n},(_,i)=>paired&&i===n-1?[i,i+1]:[i])
  const N=9;
  const anchors=Array.from({length:points+1},()=>span(2,0.12));
  const W=Array.from({length:N},(_,i)=>{
    const pt=i<points?anchors[i]:span(2,.12);
    const raw=anchors.map(a=>(.01**2+norm2(minus(pt,a)))**-1.5)
    const sum=raw.reduce((x,y)=>x+y,0)
    return raw.slice(0,-1).map(q=>q/sum)
  })
  let heads=Array.from({length:3},()=>Array.from({length:points},()=>span(2,8)))
  if(trial%10===1)heads[2]=heads[1];
  if(trial%10===2)heads[2]=heads[0].map((a,i)=>a.map((x,k)=>(x+heads[1][i][k])/2))
  if(trial%10===3)for(let w of W)w[1]=w[0];
  if(trial%10===4)for(let w of W)w[n-2]=0;
  let target=Array.from({length:points},()=>span(2,9))
  if(trial%5===0)for(let site of sites){
    let a=rng(),b=(1-a)*rng()
    for(let v of site)target[v]=heads[0][v].map((x,k)=>a*x+b*heads[1][v][k]+(1-a-b)*heads[2][v][k])
  }
  let [o,u]=compose(sites,W,heads,target),r=P(o,u);
  for(let row of r.p){
    out.feas=Math.max(out.feas,Math.abs(row[0]+row[1]+row[2]-1),-Math.min(...row))
  }
  if(trial%5===0)out.worstConvexLoss=Math.max(out.worstConvexLoss,r.loss)
  let track=target.slice()
  for(let j=0;j<n;j++)for(let i of sites[j])track[i]=[0,1].map(k=>heads.reduce((s,d,l)=>s+d[i][k]*r.p[j][l],0))
  out.weightErr=Math.max(out.weightErr,...minus(compose(sites,W,heads,track)[1],r.pred).map(Math.abs));
  let pe=minus(u,r.pred),gap=0;
  for(let j=0;j<3**n;j++){
    let v=u.map((z,i)=>o.reduce((a,opts,k)=>a+opts[Math.floor(j/(3**k))%3][i],0))
    gap=Math.max(gap,2*dot(pe,minus(v,r.pred))/N)
    out.vertices++
    out.worstBound=Math.max(out.worstBound,r.lb-norm2(minus(v,u))/N)
    out.worstProjection=Math.max(out.worstProjection,r.loss+norm2(minus(v,r.pred))/N-norm2(minus(v,u))/N);
  }
  out.cert=Math.max(out.cert,gap);out.certError=Math.max(out.certError,Math.abs(gap-r.gap));
  let rr=P(o.slice().reverse().map(h=>[h[2],h[0],h[1]]),u)
  out.permuted=Math.max(out.permuted,Math.abs(rr.loss-r.loss))
  out.cases++
}
for(let k of Object.keys(out))if(!['cases','vertices'].includes(k))assert(out[k]<1e-8,k)
return out
};console.log(run(projectSites,makePlan))
