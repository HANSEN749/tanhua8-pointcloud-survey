import os
from assess import *
from collections import Counter
cache=Path('blind.npy')
if not cache.exists():
 bs=[]
 with laspy.open(os.environ['SURVEY_LAS']) as reader:
  for g in reader.chunk_iterator(1000000):bs.append(np.c_[g.x[9::104],g.y[9::104],g.z[9::104]].astype('f4'))
 np.save(cache,np.concatenate(bs))
b=np.load(cache);checks={};struct={};ops=json.loads(Path('open.json').read_text());versions=[model('baseline'),model('.')]
for n in ['S','N']:
 u,y,z=b.T;w=next(q for q in walls if q[0]==n);s=(u>w[2]+.09)&(u<w[3]-.09)&(abs(y-np.interp(u,w[2:4],w[4:6]))<.26)&(z>.18)&(z<6.5)
 ss=[]
 for m in versions:ss.append(stats(dist(scene(m,[q[2] for q in m[2] if q[2]==n or q[2].startswith(n+'-')]),b[s])))
 checks[n]=dict(count=int(sum(s)),before=ss[0],after=ss[1]);assert ss[1][1]<ss[0][1]
 for o in [op for op in ops if op['host']==n]:
  l,r,bt,tp=[o[k] for k in ['lo','hi','sill','head']];sel=(u>l-.15)&(u<r+.15)&(z>bt-.12)&(z<tp+.12)&(abs(y-(7.47 if n=='N' else -5.45))<1)
  p=b[sel];pf,th=face(n,p[:,0],p[:,2]);d=(p[:,1]-pf)/th;keep=((p[:,1]>-5.06)&(p[:,1]<-4.73)&(p[:,2]>.05)&(p[:,2]<2.53)) if o['type']=='arch' else ((d>.12)&(d<.88));p=p[keep]
  if len(p)<12:continue
  scores=[]
  for m in versions:
   members=[q[2] for q in m[2] if q[2]==n or q[2].startswith(o['id']+'-')];scores.append(stats(dist(scene(m,members),p)))
  checks[o['id']]=dict(count=len(p),before=scores[0],after=scores[1])
  if n=='N' or o['type']=='arch':
   sc=scene(versions[1],members);x=np.linspace(l+(r-l)*.25,r-(r-l)*.25,8);h=np.linspace(bt+(tp-bt)*.23,tp-(tp-bt)*.32,8);X,Z=np.meshgrid(x,h);Y=np.full_like(X,-8 if n=='S' else 9);zero=np.zeros_like(X);rays=np.stack([X,Y,Z,zero,zero+(1 if n=='S' else -1),zero],-1).astype('f4')
   hits=sc.cast_rays(od.core.Tensor(rays))['t_hit'].numpy();struct[o['id']]=float(np.isinf(hits).mean());assert struct[o['id']]>.65,(o['id'],struct[o['id']])
result={'holdout':'Original LAZ, offset 9 every 104 in each 1M chunk; tuning used other offsets. Unit mm. Measures compare candidate assembly to reference points.','stats':checks,'clearCoreFraction':struct,'keptPrior':json.loads(Path('promotion.json').read_text())['keptPrior']}
target=(Path(os.environ['SURVEY_OUTPUT'])/'复核记录.json');target.write_text(json.dumps(result,ensure_ascii=False,indent=2));print(checks,struct)
