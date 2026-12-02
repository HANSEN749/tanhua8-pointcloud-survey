import os
import numpy as np
from scipy.signal import find_peaks
from faces import interp_basis,surface
def pair_patch(points,l,r,bot,top,zero,nom):
 sel=(points[:,0]>=l)&(points[:,0]<=r)&(points[:,1]>bot+.12)&(points[:,1]<top-.14)&(abs(points[:,1]-3.6)>.17)
 b=points[sel];b=b[::max(1,len(b)//14000)]
 if len(b)<50:return None
 u,z,y=b.T;uc=(l+r)/2;zc=np.median(z);X=np.c_[np.ones(len(u)),u-uc,z-zc];hist,e=np.histogram(y,np.arange(-.55,.559,.008));pk,_=find_peaks(hist,distance=4)
 init=sorted(pk,key=lambda i:-hist[i])[:4];best=None
 for i in init[:2]:
  for side in [-1,1]:
   for guess in [nom,.075,.19]:
    d=guess;c=np.array([e[i]+.004,0.,0.])
    for _ in range(5):
     resid=y-np.sum(X*c,axis=1);second=abs(resid-side*d)<abs(resid);dd=resid-second*side*d;wt=np.minimum(1,.014/(abs(dd)+1e-6))**1.7
     A=np.c_[X,side*second];w=wt**.5
     sol=np.linalg.lstsq(np.vstack([A*w[:,None],[0,0,0,1.5]]),np.r_[y*w,1.5*d],rcond=None)[0];c=sol[:3];c[1:]=np.clip(c[1:],-.09,.09);d=np.clip(sol[3],.045,.45)
    resid=y-np.sum(X*c,axis=1);err=np.minimum(abs(resid),abs(resid-side*d))
    score=np.mean(np.minimum(err,.095))+max(0,.07-np.mean(abs(resid-side*d)<.026))*.04
    if best is None or score<best[0]:best=score,c.copy(),side*d
 _,c,delta=best
 # Use one gentle bend on long spans only.
 uk=np.linspace(l,r,3 if r-l>3.9 else 2);zk=np.array([bot,top]);D=(interp_basis(u,uk)[:,:,None]*interp_basis(z,zk)[:,None,:]).reshape(len(u),-1)
 baseline=np.sum(X*c,axis=1);dy=y-baseline;target=dy-np.where(abs(dy-delta)<abs(dy),delta,0);wt=np.minimum(1,.014/(abs(target)+1e-6))**1.5
 M=D*wt[:,None]**.5;coef=np.linalg.lstsq(np.vstack([M,np.eye(D.shape[1])*2]),np.r_[target*wt**.5,np.zeros(D.shape[1])],rcond=None)[0].reshape(len(uk),-1)
 def value(U,Z):return c[0]+c[1]*(U-uc)+c[2]*(Z-zc)+surface(U,Z,uk,zk,coef)+delta/2
 return value,abs(delta)
