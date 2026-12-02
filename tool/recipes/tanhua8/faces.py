import os
import numpy as np,json
from pathlib import Path
from core import walls,section
def interp_basis(x,knots):
 x=np.clip(x,knots[0],knots[-1]);i=np.clip(np.searchsorted(knots,x)-1,0,len(knots)-2);t=(x-knots[i])/(knots[i+1]-knots[i])
 B=np.zeros((x.size,len(knots)));idx=np.arange(x.size);B[idx,i]=1-t;B[idx,i+1]=t
 return B
def surface(u,z,U,Z,A):
 shape=u.shape;return np.einsum('ij,jk,ik->i',interp_basis(u.ravel(),U),A,interp_basis(z.ravel(),Z)).reshape(shape)
def modal(t):
 if len(t)<6:return np.nan
 bins=np.arange(-.16,.165,.008);h,ed=np.histogram(t,bins);j=np.argmax(np.convolve(h,[1,2,1],'same'));q=t[abs(t-(ed[j]+.004))<.018];return np.median(q) if len(q) else np.nan
def base(n,x,z):
 if n=='N':return 7.36+.024*x+.012*(z-3.62)
 return -5.73-.005*x+.022*z
stations={'N':[-6.98,-3.9,-1.76,1.68,4.73,8.35],'S':[-5.38,-3.75,-1.61,1.83,5.05,8.53]}
def fit(name):
 w=next(w for w in walls if w[0]==name);b=section(w);x,z,r=b.T;y=np.interp(x,w[2:4],w[4:6])+r;out=[]
 for level,(zlo,zhi) in enumerate([(-.24,3.62),(3.62,9.4)]):
  uk=np.array(stations[name]);zk=np.array([zlo,1.5,3.62] if level==0 else [3.62,5.8,9.4])
  m=(z>zlo+.13)&(z<zhi-.03)&(abs(z-3.62)>.24)
  if name=='S':m&=~((x>-1.51)&(x<1.34)&(z<3.66))
  xx,zz,yy=x[m],z[m],y[m];res=yy-base(name,xx,zz);idx=np.floor((xx-uk[0])/.24).astype(int)*100+np.floor((zz-zlo)/.28).astype(int)
  order=np.argsort(idx);keys,first,count=np.unique(idx[order],return_index=True,return_counts=True)
  samples=[]
  for i,j in zip(first,count):
   ids=order[i:i+j];val=modal(res[ids])
   if np.isfinite(val):samples.append((xx[ids].mean(),zz[ids].mean(),val))
  X,H,R=np.array(samples).T;D=(interp_basis(X,uk)[:,:,None]*interp_basis(H,zk)[:,None,:]).reshape(len(X),-1);weights=np.ones(len(X))
  for _ in range(8):
   ww=np.sqrt(weights);c=np.linalg.lstsq(np.vstack([D*ww[:,None],np.eye(D.shape[1])*.29]),np.r_[R*ww,np.zeros(D.shape[1])],rcond=None)[0];err=D@c-R;weights=np.minimum(1,.015/(abs(err)+1e-6))
  A=c.reshape(len(uk),len(zk));primary=base(name,xx,zz)+surface(xx,zz,uk,zk,A)
  thick=[]
  for l,r in zip(uk,uk[1:]):
   q=(xx>l+.18)&(xx<r-.18);p0=.265 if name=='N' or level==1 or r<=1.83 else .46
   v=yy[q]-primary[q];sel=v[abs(v-p0)<.073];thick.append(round(float(np.median(sel)) if len(sel)>45 else p0,3))
  out.append(dict(U=uk.tolist(),Z=zk.tolist(),A=A.tolist(),T=thick))
 return out
def face(name,u,z):
 ret=np.zeros(u.shape);th=np.zeros(u.shape)
 for i,param in enumerate(params[name]):
  U,Z,A=map(np.asarray,[param['U'],param['Z'],param['A']]);mask=(z<3.62) if i==0 else (z>=3.62)
  ret[mask]=base(name,u[mask],z[mask])+surface(u[mask],z[mask],U,Z,A)
  th[mask]=np.array(param['T'])[np.clip(np.searchsorted(U,u[mask])-1,0,len(U)-2)]
 return ret,th
if __name__=='__main__':
 params={n:fit(n) for n in ['N','S']};Path('params.json').write_text(json.dumps(params))
else:
 params=json.loads(Path('params.json').read_text())
