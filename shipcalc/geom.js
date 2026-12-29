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

  /**
   * pts: {V,A,B,C,AB,AC,BC,S} each [x,y] in image pixels. w,h image size. strawCm.
   * fOverride: focal length in px (optional). Returns {dims:[L1,L2,L3] cm, f, fSource, strawEdge}.
   */
  function measure(pts,w,h,strawCm,fOverride){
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
    else if(vpx.every(Boolean)){
      const fs=[];
      for(const [i,j] of [[0,1],[0,2],[1,2]]){const q=-(vpx[i][0]*vpx[j][0]+vpx[i][1]*vpx[j][1]); if(q>0)fs.push(Math.sqrt(q));}
      if(fs.length===3){fs.sort((a,b)=>a-b);const m=fs[1]; if(m>0.3*diag&&m<2.5*diag){f=m;src='vanishing';}}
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
    return {dims:t.map(x=>x*k),f,fSource:src,strawEdge:best,ts,dirs,resid,mismatch};
  }
  const api={measure};
  if(typeof module!=='undefined')module.exports=api; else root.Geom=api;
})(this);
