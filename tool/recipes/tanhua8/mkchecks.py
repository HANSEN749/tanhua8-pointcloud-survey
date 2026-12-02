import os
from assess import *
b=raw_hold();m=model('.')
for n in ['S','N','W','E']:
 if n in ['S','N']:
  e=np.load('eval'+n+'.npz');bb=e['p'];d=e['new'];k=0
 else:
  w=next(t for t in walls if t[0]==n);_,k,l,r,v0,v1,t=w;u=b[:,k];sel=(u>l+.09)&(u<r-.09)&(abs(b[:,1-k]-np.interp(u,[l,r],[v0,v1]))<min(t,.26))&(b[:,2]>.18)&(b[:,2]<6.5)
  if n=='W':sel&=(u>2.4)&(u<6.75)
  bb=b[sel];d=dist(scene(m,[n]),bb)
 np.savez_compressed('chk_'+n+'.npz',u=bb[:,k],z=bb[:,2],e=d)
