'use strict';
const rl=require('node:readline').createInterface({input:process.stdin});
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
rl.on('line',s=>{
 const {id,options,target}=JSON.parse(s);
 const r=projectSites(options,target);
 process.stdout.write(JSON.stringify({id,p:r.p,loss:r.loss,lb:r.lb,gap:r.gap})+'\n')
});
