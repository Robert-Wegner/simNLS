import { c36Network, decode, densities } from './model.js';

const dot = (a,b) => a[0]*b[0]+a[1]*b[1];
const rotate = ([x,y]) => [-y,x];
const stride = 78;

export function transportTerms(state,p) {
  const { grid, length, d1, d3, transport3Ratio:s, transportStrength:nu, transportLength:ell }=p;
  const count=grid*grid, inv=grid/(2*length);
  const cell=i=>state.subarray(i*stride,(i+1)*stride);
  const neighbors=i=>{
    const x=i%grid,y=Math.floor(i/grid);
    return [[y*grid+(x+grid-1)%grid,y*grid+(x+1)%grid], [((y+grid-1)%grid)*grid+x,((y+1)%grid)*grid+x]];
  };
  const refs=[p.r1,p.r2,p.r3], fluidOffsets=[0,76], dispersions=[d1,d3], ratios=[1,s];
  const rho=Array.from({length:count},(_,i)=>densities(cell(i)));
  const q=rho.map(values=>values.map((v,j)=>v/(refs[j]+v)));
  const cache=q.map((input,i)=>{
    const u=cell(i), theta=decode(u,rho[i][1]);
    const active=p.fixed ?? theta;
    const G=c36Network(input,active,p).coupling;
    const a=G[4], c=p.transportChiral ? G[5] : 0;
    const adjacent=neighbors(i);
    const g=adjacent.map(([lo,hi])=>inv*(q[hi][2]-q[lo][2]));
    const scaled=g.map(v=>ell*v), norm=Math.hypot(1,...scaled);
    const b=scaled.map(v=>v/norm), rb=rotate(b);
    const A=b.map((v,j)=>nu*input[1]*(a*v+c*rb[j]));
    const momentum=fluidOffsets.map(j=>adjacent.map(([lo,hi])=>inv*(u[j]*(cell(hi)[j+1]-cell(lo)[j+1])-u[j+1]*(cell(hi)[j]-cell(lo)[j]))));
    const currents=momentum.map((v,k)=>v.map((pa,j)=>dispersions[k]*(pa-rho[i][2*k]*ratios[k]*A[j])));
    const J=currents[0].map((v,j)=>v+s*currents[1][j]), rJ=rotate(J);
    const v=J.map((entry,j)=>a*entry-c*rJ[j]);
    const projection=dot(v,b);
    const tg=v.map((entry,j)=>-nu*input[1]*ell*(entry-b[j]*projection)/norm);
    const neural=c36Network(input,active,p,0,[-nu*dot(J,b),p.transportChiral ? -nu*dot(J,rb) : 0]);
    const dq=neural.dq.map(value=>input[1]*value);
    dq[1]-=nu*dot(J,b.map((value,j)=>a*value+c*rb[j]));
    const gamma=neural.dg.map(value=>p.fixed ? 0 : value/(p.r2+rho[i][1]));
    const slope=refs.map((value,j)=>value/(value+rho[i][j])**2);
    const alpha=slope[1]*dq[1]-dotGenes(gamma,theta);
    const energy=ratios.reduce((sum,ratio,k)=>sum+dispersions[k]*
      (-ratio*dot(A,momentum[k])+0.5*rho[i][2*k]*ratio**2*dot(A,A)),0);
    return { A,tg,dq,gamma,alpha,slope,energy,currents,momentum,outputs:G.slice(4) };
  });
  const force=new Float64Array(state.length);
  for(let i=0;i<count;i++) {
    const u=cell(i), v=cache[i], base=i*stride, adjacent=neighbors(i);
    const div=adjacent.reduce((sum,[lo,hi],axis)=>sum+inv*(cache[hi].tg[axis]-cache[lo].tg[axis]),0);
    fluidOffsets.forEach((j,k)=>{
      const ratio=ratios[k], d=dispersions[k], family=2*k;
      const potential=v.slope[family]*(v.dq[family]-(k ? div : 0));
      force[base+j]=potential*u[j];
      force[base+j+1]=potential*u[j+1];
      adjacent.forEach(([lo,hi],axis)=>{
        const A=ratio*v.A[axis], left=ratio*cache[lo].A[axis], right=ratio*cache[hi].A[axis];
        const term=part=>inv*(right*cell(hi)[j+part]-left*cell(lo)[j+part]+A*(cell(hi)[j+part]-cell(lo)[j+part]));
        force[base+j]+=d/2*(-term(1)+A*A*u[j]);
        force[base+j+1]+=d/2*(term(0)+A*A*u[j+1]);
      });
    });
    for(let k=0;k<=36;k++) {
      const j=2+2*k;
      for(let part=0;part<2;part++) {
        force[base+j+part]=v.alpha*u[j+part]+(k ? v.gamma[k-1]*u[2+part] : 0);
        if(k) force[base+2+part]+=v.gamma[k-1]*u[j+part];
      }
    }
    cache[i].divergence=div;
  }
  return { force, cache, energy:cache.reduce((sum,v)=>sum+v.energy,0)*(length/grid)**2 };
}

function dotGenes(a,b) { return a.reduce((sum,v,k)=>sum+v*b[k],0); }

export function transportMidpoint(state,p,duration) {
  if (p.transportStrength===0) return state;
  let mid=state;
  for(let iteration=0;iteration<=50;iteration++) {
    const { force }=transportTerms(mid,p), next=new Float64Array(state.length);
    let residual=0;
    for(let i=0;i<state.length;i+=stride) {
      let error=0,norm=0;
      for(let j=0;j<stride;j++) {
        const k=i+j, rate=j%2 ? -force[k-1] : force[k+1];
        next[k]=state[k]+duration/2*rate;
        error+=(next[k]-mid[k])**2;
        norm+=state[k]**2;
      }
      residual=Math.max(residual,Math.sqrt(error/Math.max(1,norm)));
    }
    if(residual<=1e-12) {
      state.forEach((v,i)=>{state[i]=v+duration*(i%2 ? -force[i-1] : force[i+1]);});
      return state;
    }
    mid=next;
  }
  throw new Error('C36 transport midpoint failed to converge. Reduce the timestep.');
}
