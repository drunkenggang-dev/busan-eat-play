// Single-photo box measurement. Points: V (corner), A,B,C (far ends of 3 edges from V),
// AB,AC,BC (the other 3 visible box vertices), S (far tip of the reference straw lying on an edge from V).
// A=V+e1*L1, B=V+e2*L2, C=V+e3*L3, AB=V+e1+e2, AC=V+e1+e3, BC=V+e2+e3.
(function (root) {
  const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
  const add=(a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]];
  const mul=(a,s)=>[a[0]*s,a[1]*s,a[2]*s];
  const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const norm=a=>Math.sqrt(dot(a,a));
  const unit=a=>mul(a,1/norm(a));

  // line through two image points in homogeneous coords
  const line=(p,q)=>unit(cross([p[0],p[1],1],[q[0],q[1],1]));
  // least-squares intersection of lines (each normalized): minimize sum (l·x)^2 -> smallest eigvec of sum l l^T
  function intersect(lines){
    // normal equations on homogeneous 3x3, solve via inverse power iteration
    const M=[[0,0,0],[0,0,0],[0,0,0]];
    for(const l of lines)for(let i=0;i<3;i++)for(let j=0;j<3;j++)M[i][j]+=l[i]*l[j];
    // smallest eigenvector via solving with shifted inverse iteration
    let x=[1,1,1];
    const inv=inv3(addDiag(M,1e-12));
    for(let it=0;it<60;it++){x=unit(matv(inv,x));}
    return x; // homogeneous
  }
  function addDiag(M,e){return M.map((r,i)=>r.map((v,j)=>v+(i===j?e:0)));}
  function matv(M,v){return [dot(M[0],v),dot(M[1],v),dot(M[2],v)];}
  function inv3(m){
    const [a,b,c]=m[0],[d,e,f]=m[1],[g,h,i]=m[2];
    const A=e*i-f*h,B=-(d*i-f*g),C=d*h-e*g;
    const det=a*A+b*B+c*C;
    return [[A/det,-(b*i-c*h)/det,(b*f-c*e)/det],[B/det,(a*i-c*g)/det,-(a*f-c*d)/det],[C/det,-(a*h-b*g)/det,(a*e-b*d)/det]];
  }

  // least squares for  mu*r = P0 + t*d  -> unknown (mu,t). returns t
  function ray_line(r,P0,d){
    // mu*r - t*d = P0 ; normal equations
    const a11=dot(r,r),a12=-dot(r,d),a22=dot(d,d);
    const b1=dot(r,P0),b2=-dot(d,P0);
    const det=a11*a22-a12*a12;
    const mu=(b1*a22-a12*b2)/det,t=(a11*b2-a12*b1)/det;
    return {mu,t};
  }

  // ---------- nonlinear refinement (Levenberg-Marquardt) ----------
  function rodrigues(v){const th=norm(v);if(th<1e-12)return [[1,0,0],[0,1,0],[0,0,1]];const k=mul(v,1/th),c=Math.cos(th),s=Math.sin(th),C=1-c;
    return [[c+k[0]*k[0]*C,k[0]*k[1]*C-k[2]*s,k[0]*k[2]*C+k[1]*s],[k[1]*k[0]*C+k[2]*s,c+k[1]*k[1]*C,k[1]*k[2]*C-k[0]*s],[k[2]*k[0]*C-k[1]*s,k[2]*k[1]*C+k[0]*s,c+k[2]*k[2]*C]];}
  const matmul=(A,B)=>A.map(r=>[0,1,2].map(j=>r[0]*B[0][j]+r[1]*B[1][j]+r[2]*B[2][j]));
  function solveLin(A,b){const n=b.length;const M=A.map((r,i)=>[...r,b[i]]);
    for(let i=0;i<n;i++){let p=i;for(let r=i+1;r<n;r++)if(Math.abs(M[r][i])>Math.abs(M[p][i]))p=r;[M[i],M[p]]=[M[p],M[i]];if(Math.abs(M[i][i])<1e-14)return null;
      for(let r=i+1;r<n;r++){const f=M[r][i]/M[i][i];for(let c=i;c<=n;c++)M[r][c]-=f*M[i][c];}}
    const x=new Array(n);for(let i=n-1;i>=0;i--){let s=M[i][n];for(let c=i+1;c<n;c++)s-=M[i][c]*x[c];x[i]=s/M[i][i];}return x;}
  // init: {f,R0(3x3 cols=axes),X0,abc,s1,s2,fixF,diag}
  function refine(pts,w,h,ref,init){
    const cx=w/2,cy=h/2;const hasP=!!(pts.S2&&pts.S3);
    const obs=[];const add=(key,fn)=>obs.push([pts[key],fn]);
    const ax=(i)=>{const v=[0,0,0];v[i]=1;return v;};
    const combos={V:[0,0,0],A:[1,0,0],B:[0,1,0],C:[0,0,1],AB:[1,1,0],AC:[1,0,1],BC:[0,1,1]};
    const coords=[];const targets=[];
    for(const k in combos){coords.push({kind:'box',m:combos[k]});targets.push(pts[k]);}
    if(hasP){const m1=[0,0,0],m2=[0,0,0],m3=[0,0,0];m1[init.s1]=1;m2[init.s2]=1;m3[init.s1]=1;m3[init.s2]=1;
      coords.push({kind:'ref',m:m1});targets.push(pts.S);coords.push({kind:'ref',m:m2});targets.push(pts.S2);coords.push({kind:'ref',m:m3});targets.push(pts.S3);}
    else {const m1=[0,0,0];m1[init.s1]=1;coords.push({kind:'ref',m:m1});targets.push(pts.S);}
    const lf0=Math.log(init.f);
    function resid(th){
      const f=init.fixF?init.f:th[0];const R=matmul(rodrigues([th[1],th[2],th[3]]),init.R0);const X0=[th[4],th[5],th[6]];const L=[th[7],th[8],th[9]];
      const r=[];
      coords.forEach((c,n)=>{const q=[0,0,0];for(let i=0;i<3;i++){const len=c.kind==='box'?L[i]:ref;const mm=c.m[i]*len;q[0]+=R[0][i]*mm;q[1]+=R[1][i]*mm;q[2]+=R[2][i]*mm;}
        const X=[q[0]+X0[0],q[1]+X0[1],q[2]+X0[2]];const t=targets[n];
        if(X[2]<=1e-6){r.push(1e4,1e4);return;}
        r.push(cx+f*X[0]/X[2]-t[0],cy+f*X[1]/X[2]-t[1]);});
      if(!init.fixF)r.push(40*(Math.log(f)-lf0));
      return r;}
    let th=[init.f,0,0,0,init.X0[0],init.X0[1],init.X0[2],init.abc[0],init.abc[1],init.abc[2]];
    const n=th.length;let lam=1e-2;let r=resid(th);let cost=r.reduce((s,v)=>s+v*v,0);const cost0=cost;
    for(let it=0;it<60;it++){
      const J=[];for(let j=0;j<n;j++){const e=Math.max(1e-6,Math.abs(th[j])*1e-5);const t2=th.slice();t2[j]+=e;const r2=resid(t2);J.push(r2.map((v,i)=>(v-r[i])/e));}
      if(init.fixF)for(let i=0;i<J[0].length;i++)J[0][i]=0;
      const JtJ=[],Jtr=[];for(let a=0;a<n;a++){JtJ.push([]);Jtr.push(J[a].reduce((s,v,i)=>s+v*r[i],0));for(let b=0;b<n;b++)JtJ[a].push(J[a].reduce((s,v,i)=>s+v*J[b][i],0));}
      let improved=false;
      for(let tries=0;tries<8;tries++){
        const A=JtJ.map((row,i)=>row.map((v,j)=>v+(i===j?lam*(v+1e-9)+(init.fixF&&i===0?1:0):0)));
        const d=solveLin(A,Jtr.map(v=>-v));if(!d){lam*=10;continue;}
        const t2=th.map((v,i)=>v+d[i]);const r2=resid(t2);const c2=r2.reduce((s,v)=>s+v*v,0);
        if(isFinite(c2)&&c2<cost){th=t2;r=r2;const dc=cost-c2;cost=c2;lam=Math.max(lam/3,1e-9);improved=true;if(dc<1e-6*cost)it=999;break;}else lam*=4;}
      if(!improved)break;}
    const nres=r.length-(init.fixF?0:1);
    return {th,f:init.fixF?init.f:th[0],dims:[Math.abs(th[7]),Math.abs(th[8]),Math.abs(th[9])],rms:Math.sqrt(cost/nres),rms0:Math.sqrt(cost0/nres)};
  }

  /**
   * pts: {V,A,B,C,AB,AC,BC,S} each [x,y] in image pixels. w,h image size. strawCm.
   * fOverride: focal length in px (optional). Returns {dims:[L1,L2,L3] cm, f, fSource, strawEdge}.
   */
  function measure(pts,w,h,strawCm,fOverride,opts_noRefine){
    const c=[w/2,h/2], diag=Math.hypot(w,h);
    const P=k=>pts[k];
    // edge lines grouped by direction
    const g1=[['V','A'],['B','AB'],['C','AC']];
    const g2=[['V','B'],['A','AB'],['C','BC']];
    const g3=[['V','C'],['A','AC'],['B','BC']];
    const vps=[g1,g2,g3].map(g=>intersect(g.map(([a,b])=>line(P(a),P(b)))));
    // vanishing point in pixels (may be at infinity)
    const vpx=vps.map(v=>Math.abs(v[2])>1e-9?[v[0]/v[2]-c[0],v[1]/v[2]-c[1]]:null);
    let f=null,src='prior';
    if(fOverride){f=fOverride;src='given';}
    else {
      const fs=[];
      for(const [i,j] of [[0,1],[0,2],[1,2]]){if(!vpx[i]||!vpx[j])continue;const q=-(vpx[i][0]*vpx[j][0]+vpx[i][1]*vpx[j][1]); if(q>0)fs.push(Math.sqrt(q));}
      if(fs.length>=1){fs.sort((a,b)=>a-b);const m=fs[Math.floor(fs.length/2)]; if(m>0.3*diag&&m<2.5*diag){const w=(root.Geom&&root.Geom.blend)||0;f=Math.exp((1-w)*Math.log(m)+w*Math.log(0.62*diag));src='vanishing';}}
    }
    if(!f){f=0.62*diag;src='prior';}
    const ray=p=>[p[0]-c[0],p[1]-c[1],f];
    const dirs=vps.map((v,i)=>{
      // direction in camera coords = K^-1 * vp ; sign so it points from V toward far end
      let d=Math.abs(v[2])>1e-9?[v[0]/v[2]-c[0],v[1]/v[2]-c[1],f]:[v[0],v[1],0];
      d=unit(d);
      const far=[P('A'),P('B'),P('C')][i];
      const rV=ray(P('V')),rF=ray(far);
      // far point is further along the edge: check using rough depth ordering via lines
      const tmp=ray_line(rF,rV,d); if(tmp.t<0)d=mul(d,-1);
      return d;
    });
    const rV=ray(P('V'));
    const t=[P('A'),P('B'),P('C')].map((p,i)=>ray_line(ray(p),rV,dirs[i]).t);
    // reference square(s): S (and optionally S2) are the ends of reference length along edges from V
    const ends=[P('A'),P('B'),P('C')];
    const cosTo=(Sp,i)=>{const sv=[Sp[0]-P('V')[0],Sp[1]-P('V')[1]],ev=[ends[i][0]-P('V')[0],ends[i][1]-P('V')[1]];return (sv[0]*ev[0]+sv[1]*ev[1])/(Math.hypot(...sv)*Math.hypot(...ev));};
    const ranked=Sp=>[0,1,2].sort((i,j)=>cosTo(Sp,j)-cosTo(Sp,i));
    const r1=ranked(P('S')),best=r1[0];
    const ks=[strawCm/ray_line(ray(P('S')),rV,dirs[best]).t];
    let mismatch=0;
    if(pts.S2){const r2=ranked(pts.S2);const e2=r2[0]!==best?r2[0]:r2[1];ks.push(strawCm/ray_line(ray(pts.S2),rV,dirs[e2]).t);mismatch=Math.abs(Math.log(ks[0]/ks[1]));}
    const k=Math.exp(ks.reduce((s,v)=>s+Math.log(v),0)/ks.length);
    const ts=strawCm/k;
    let resid=0;
    [g1,g2,g3].forEach((gr,i)=>{const v=vps[i];if(Math.abs(v[2])<1e-9){return;}const vp=[v[0]/v[2],v[1]/v[2]];
      gr.forEach(([a,b])=>{const l=line(P(a),P(b));const n=Math.hypot(l[0],l[1]);const dist=Math.abs(l[0]*vp[0]+l[1]*vp[1]+l[2])/n;
        const mid=[(P(a)[0]+P(b)[0])/2,(P(a)[1]+P(b)[1])/2];const dd=Math.hypot(vp[0]-mid[0],vp[1]-mid[1])||1;resid+=Math.pow(dist/dd,2);});});
    let dimsOut=t.map(x=>x*k),rms=null,refined=false;
    if(!opts_noRefine){
      try{
        // orthonormal axes from dirs (keep handedness of dirs)
        let e1=unit(dirs[0]);let e2=sub(dirs[1],mul(e1,dot(dirs[1],e1)));e2=unit(e2);let e3=cross(e1,e2);if(dot(e3,dirs[2])<0)e3=mul(e3,-1);
        const R0=[[e1[0],e2[0],e3[0]],[e1[1],e2[1],e3[1]],[e1[2],e2[2],e3[2]]];
        const s2idx=pts.S2?(()=>{const r2=ranked(pts.S2);return r2[0]!==best?r2[0]:r2[1];})():null;
        const rr=refine(pts,w,h,strawCm,{f,R0,X0:mul(rV,k),abc:t.map(x=>x*k),s1:best,s2:s2idx,fixF:!!fOverride});
        const rel=rr.dims.map((v,i)=>Math.abs(v/dimsOut[i]-1));
        if(isFinite(rr.rms)&&rr.rms<=rr.rms0&&Math.max(...rel)<0.35&&rr.f>0.3*diag&&rr.f<3*diag){dimsOut=rr.dims;rms=rr.rms;refined=true;f=rr.f;}
        else rms=rr.rms0;
      }catch(e){}
    }
    return {dims:dimsOut,f,fSource:src,strawEdge:best,ts,dirs,resid,mismatch,rms,refined};
  }
  const api={measure,blend:0.3};
  if(typeof module!=='undefined')module.exports=api; else root.Geom=api;
})(this);
