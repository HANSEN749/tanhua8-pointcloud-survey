import os
import os
os.environ['OMP_NUM_THREADS']='4'
import numpy as np,json,laspy,open3d as od
from pathlib import Path
from core import walls
from faces import face
def raw_hold():
 p=Path('independent.npy')
 if p.exists():return np.load(p)
 bs=[]
 with laspy.open(os.environ['SURVEY_LAS']) as f:
  for g in f.chunk_iterator(1000000):
   bs.append(np.column_stack([g.x[7::104],g.y[7::104],g.z[7::104]]).astype('f4'))
 b=np.concatenate(bs);np.save(p,b);return b
def model(path):
 p=Path(path);q=np.load(p/'semantic.npz');return q['v'],q['f'],json.loads((p/'parts.json').read_text())
def scene(model,ids):
 v,f,r=model;ff=np.concatenate([f[s:s+m] for s,m,n,k in r if n in ids]);sel,inv=np.unique(ff,return_inverse=True);sc=od.t.geometry.RaycastingScene();sc.add_triangles(od.core.Tensor(v[sel]),od.core.Tensor(inv.reshape(-1,3).astype('u4')));return sc
def dist(sc,b):return sc.compute_distance(od.core.Tensor(np.ascontiguousarray(b,dtype='f4'))).numpy()
def stats(ds):return [round(float(x),1) for x in np.percentile(ds*1000,[50,90,95])]
if __name__=='__main__':
 b=raw_hold();old=model('baseline');new=model('.');summary={}
 for w in walls[:25]:
  n,k,l,r,v0,v1,t=w;u=b[:,k];res=b[:,1-k]-np.interp(u,[l,r],[v0,v1]);sel=(abs(res)<min(t,.26))&(u>l+.09)&(u<r-.09)&(b[:,2]>.18)&(b[:,2]<6.5)
  if n=='W':sel&=(u>2.4)&(u<6.75)
  bb=b[sel]
  if len(bb)<50:continue
  errors=[];sets=[]
  for mo in [old,new]:
   ids=[q[2] for q in mo[2] if q[2]==n or q[2].startswith(n+'-')];sc=scene(mo,ids);e=dist(sc,bb);errors.append(e);sets.append(stats(e))
  summary[n]=sets
  if n in ['S','N']:np.savez_compressed('eval'+n+'.npz',p=bb,old=errors[0],new=errors[1])
  print(n,len(bb),*sets,flush=True)
 # Grade selective opening returns against the correctly hosted assembly, not interior room geometry.
 for n in ['N','S']:
  ops=json.loads(Path('old-open.json').read_text());xx,yy,zz=b.T
  for o in [i for i in ops if i['host']==n]:
   l,r,bt,tp=[o[k] for k in ['lo','hi','sill','head']];sel=(xx>l-.15)&(xx<r+.15)&(zz>bt-.12)&(zz<tp+.12)&(abs(yy-(7.47 if n=='N' else -5.45))<1.0);p=b[sel]
   pf,th=face(n,p[:,0],p[:,2]);depth=(p[:,1]-pf)/th
   if o['type']=='arch':take=(p[:,1]>-5.06)&(p[:,1]<-4.73)&(p[:,2]>.05)&(p[:,2]<2.53)
   else:take=(depth>.12)&(depth<.88)
   p=p[take]
   if len(p)<12:continue
   sets=[]
   for mo in [old,new]:
    ids=[q[2] for q in mo[2] if q[2]==n or q[2].startswith(o['id']+'-')];e=dist(scene(mo,ids),p);sets.append(stats(e))
   summary[o['id']]=sets;print(o['id'],len(p),*sets,flush=True)
 Path('results.json').write_text(json.dumps(summary))
