import os
from core import *
import json
from matplotlib.path import Path as MPath
from scipy.stats import binned_statistic_2d
from scipy.spatial import cKDTree
from skimage.morphology import remove_small_objects,remove_small_holes
out=Path(os.environ['SURVEY_OUTPUT']);out.mkdir(exist_ok=True)
from faces import face,params,surface,interp_basis
reveals=json.loads(Path("reveals.json").read_text())
parts=[];catalog=[];openings=[]
def add(name,kind,v,f):
 if len(f)==0:return
 v=np.asarray(v).reshape(-1,3);f=np.asarray(f,dtype=int).reshape(-1,3);ids,inv=np.unique(f,return_inverse=True)
 parts.append((v[ids].astype('f4'),inv.reshape(-1,3).astype('i4')));catalog.append(dict(id=name,kind=kind))
def shell(name,kind,v1,v2,mask):
 img=np.arange(v1.shape[0]*v1.shape[1]).reshape(v1.shape[:2]);g=[img[:-1,:-1],img[:-1,1:],img[1:,1:],img[1:,:-1]];n=img.size
 q=np.stack([i[mask] for i in g],axis=1);faces=[q[:,[0,1,2]],q[:,[0,2,3]],q[:,[2,1,0]]+n,q[:,[3,2,0]]+n];pad=np.pad(mask,1)
 for j,nb in enumerate([pad[:-2,1:-1],pad[1:-1,2:],pad[2:,1:-1],pad[1:-1,:-2]]):
  edge=mask&~nb;l=g[j][edge];r=g[(j+1)%4][edge];faces+=[np.stack([l,r,r+n],1),np.stack([l,r+n,l+n],1)]
 add(name,kind,np.concatenate([v1.reshape(-1,3),v2.reshape(-1,3)]),np.concatenate(faces))
# Opening rectangles in wall station and scan elevation, manually read from colour and depth projections.
ops={
 'S':[(-.78,.60,-.06,2.43,'arch'),(-3.48,-2.50,1.18,2.70,'lattice'),(3.91,4.53,1.78,2.54,'sash'),(5.72,6.35,1.76,2.54,'sash'),(-3.5,-2.62,4.63,5.95,'sash'),(-.4,.10,4.68,5.55,'window'),(3.90,4.48,4.61,5.50,'sash'),(5.72,6.35,4.62,5.53,'sash')],
 'N':[(-6.24,-5.40,4.70,5.73,'window'),(-.80,-.02,4.91,5.61,'window'),(7.07,7.79,4.62,5.53,'window')],
 'E':[(1.10,1.67,4.82,5.51,'window'),(2.43,3.14,5.00,5.80,'window'),(6.43,7.19,.31,2.29,'door')],
 'AN':[(9.43,10.14,.49,1.98,'window')],'AE':[(7.44,7.97,1.95,2.68,'sash')],
 'I01':[(-2.43,-1.86,.19,2.23,'door'),(-2.65,-1.80,3.79,6.33,'opening')],
 'I02':[(3.63,4.36,.30,2.13,'door'),(4.13,4.71,3.74,5.56,'opening')],
 'I03':[(-2.49,-1.92,.16,2.25,'door'),(-2.73,-1.81,3.7,6.35,'opening')],
 'I04':[(1.99,2.59,.18,2.22,'door'),(1.80,2.84,3.70,6.14,'opening')],
 'I09':[(-1.42,-.85,.15,2.35,'door'),(-.43,.41,4.92,6.12,'window')],
 'I10':[(-.55,.73,.14,2.77,'door'),(-.35,.52,4.91,6.12,'window')],
 'I12':[(1.94,2.59,.16,2.25,'door'),(1.8,2.83,3.74,6.11,'opening'),(6.86,7.94,.12,2.80,'door')],
 'I13':[(-1.55,-.83,.12,2.89,'door')],
 'I15':[(-1.54,2.03,.08,3.28,'opening'),(-.21,.78,4.86,6.14,'window')],
 'I16':[(-1.61,1.99,.08,3.28,'opening'),(-.23,.72,4.91,6.29,'window')],
 'I17':[(4.84,5.47,3.79,5.69,'opening')]}
def smooth(g,sz=1):
 ok=np.isfinite(g);w=nd.gaussian_filter(ok.astype(float),sz);s=nd.gaussian_filter(np.where(ok,g,0),sz)/np.maximum(w,1e-8);bad=w<.09
 if bad.all():return np.zeros_like(g)
 return s[tuple(nd.distance_transform_edt(bad,return_distances=False,return_indices=True))]
def vv(w,U,Z,D):
 n,k,lo,hi,v0,v1,t=w;v=v0+(v1-v0)*(U-lo)/(hi-lo)+D;return np.stack([U,v,Z] if k==0 else [v,U,Z],-1)
def grid(lo,hi,step,extras):
 e=np.array(sorted(set([lo,hi]+[x for x in extras if lo<x<hi])));l=[]
 for a,b in zip(e,e[1:]):l.extend(np.linspace(a,b,int(np.ceil((b-a)/step))+1)[:-1])
 return np.r_[l,hi]
def meshwall(w):
 name,k,lo,hi,v0,v1,tol=w;b,u,z,h=raster(w,.085)
 med=binned_statistic_2d(b[:,1],b[:,0],b[:,2],'median',bins=[z,u]).statistic
 # Use the measured paired face separation where both faces are present.
 order=np.lexsort((b[:,2],np.clip(np.searchsorted(z,b[:,1])-1,0,len(z)-2)*(len(u)-1)+np.clip(np.searchsorted(u,b[:,0])-1,0,len(u)-2)))
 bb=b[order];key=np.clip(np.searchsorted(z,bb[:,1])-1,0,len(z)-2)*(len(u)-1)+np.clip(np.searchsorted(u,bb[:,0])-1,0,len(u)-2)
 key,idx,count=np.unique(key,return_index=True,return_counts=True);sel=count>=4
 def quant(q):
  m=np.full(h.shape,np.nan);m.flat[key[sel]]=bb[idx[sel]+((count[sel]-1)*q).astype(int),2];return smooth(m,2.6)
 mn,mx=quant(.14),quant(.86);mid=(mx+mn)*.5;thick=np.maximum(mx-mn,.085 if name.startswith('I') else .12)
 if name in ('S','N','E','W','AS','AN','AE','AW'):
  # Remove station-dependent scan density banding. Keep long-wave lean and bow.
  mid=nd.gaussian_filter(mid,(5.2,5.6));thick=nd.gaussian_filter(thick,(5.2,5.6))
 if name in ('S','N','E'):
  # Pool nearby raw returns before estimating both faces. This avoids shrinking the wall
  # wherever one face has a lower point density than the opposite face.
  ub=np.linspace(lo,hi,int((hi-lo)/.28)+1);zb=np.arange(-.32,9.7,.31)
  iu=np.clip(np.searchsorted(ub,b[:,0])-1,0,len(ub)-2);iz=np.clip(np.searchsorted(zb,b[:,1])-1,0,len(zb)-2);cc=iz*(len(ub)-1)+iu
  sort=np.lexsort((b[:,2],cc));keys,start,num=np.unique(cc[sort],return_index=True,return_counts=True);ok=num>=10
  def coarseq(q):
   g=np.full((len(zb)-1,len(ub)-1),np.nan);g.flat[keys[ok]]=b[sort[start[ok]+((num[ok]-1)*q).astype(int)],2]
   g=smooth(g,.78);uu,zz=np.meshgrid((u[1:]+u[:-1])*.5,(z[1:]+z[:-1])*.5)
   return nd.map_coordinates(g,[(zz-zb[0])/(zb[1]-zb[0])-.5,(uu-lo)/(ub[1]-lo)-.5],order=1,mode='nearest')
  outer0,outer1=coarseq(.055),coarseq(.945);sep=outer1-outer0;center=coarseq(.5)
  # Observed thin single bands lie on the scanned face; reserve backing on one side.
  T=np.maximum(sep,.12);frac=np.clip((sep-.055)/.085,0,1)
  anchor=center+(.06 if name=='E' else np.where(center>=0,-.06,.06))
  mid=(1-frac)*anchor+frac*(outer0+outer1)*.5;thick=T
 if name=='W': # Densely measured inner face. Keep it in place; proxy backing faces outwards.
  mx=smooth(med,1.7);mid=mx-thick/2
 def sample(field,X,Z):return nd.map_coordinates(field,np.array([(Z-z[0])/(z[1]-z[0])-.5,(X-lo)/(u[1]-lo)-.5]),order=1,mode='nearest')
 ext=not name.startswith('I');o=ops.get(name,[])
 if name in ('S','N'):
  o=[tuple(np.mean(reveals[f'{name}-{i+1:02}']['faces'],axis=0))+(row[-1],) if f'{name}-{i+1:02}' in reveals else row for i,row in enumerate(o)]
 ue=grid(lo,hi,.16,([-1.36,1.20] if name=='S' else [])+[j for r in o for j in r[:2]]+list(np.linspace(-.78,.60,17) if name=='S' else []));ze=grid(-.24,9.4,.16,[3.43,3.62]+[j for r in o for j in r[2:4]])
 U,Z=np.meshgrid(ue,ze);C,H=np.meshgrid((ue[:-1]+ue[1:])/2,(ze[:-1]+ze[1:])/2)
 valid=h>2
 if name=='E':valid[z[:-1]>7.30]=False
 if name=='W':valid[z[:-1]>7.58]=False
 if name in ('AS','AW','AE','AN'):valid[z[:-1]>5.47]=False
 top=nd.median_filter(np.max(np.where(valid,z[1:,None],-.20),axis=0),7);bottom=nd.median_filter(np.min(np.where(valid,z[:-1,None],9),axis=0),7)
 if name=='W':top=np.minimum(top,np.interp((u[1:]+u[:-1])/2,[-5.45,7.28],[7.23,6.91]))
 if name=='AS':top[:int(.25/.085)]=2.35
 cap=np.interp(ue,(u[:-1]+u[1:])/2,top);foot=np.interp(ue,(u[:-1]+u[1:])/2,bottom);cap=np.maximum(cap,foot+.15)
 mask=(H<=((cap[1:]+cap[:-1])/2))&(H>=((foot[1:]+foot[:-1])/2))
 if not ext:
  occ=nd.binary_closing(valid,iterations=2);occ=remove_small_holes(occ,area_threshold=30);occ=remove_small_objects(occ,min_size=14)
  mask&=sample(occ.astype(float),C,H)>.38
 if name=='W':mask&=~((C>-1.73)&(C<2.07)&(H<3.63))
 if name=='AW':mask&=~((C>8.66)&(H<2.08))
 if name=='AN':mask&=~((C<9.17)&(H<2.04))
 baseZ=Z.copy()
 for j,(l,r,bot,ht,typ) in enumerate(o):
  incol=(C>l)&(C<r)
  mask&=~(incol&(H>=bot)&(H<ht))
  if typ=='arch' and name!='S':
   # Sweep the top boundary to the observed curved intrados.
   arch=1.80+(ht-1.80)*np.sqrt(np.maximum(0,1-((U-(l+r)/2)/((r-l)/2))**2))
   q=(U>=l-1e-5)&(U<=r+1e-5)&(Z>=ht-1e-6)&(Z<ht+.8)
   baseZ[q]+=(arch[q]-ht)*(1-(Z[q]-ht)/.8)
  openings.append(dict(id=f'{name}-{j+1:02}',host=name,type=typ,lo=l,hi=r,sill=bot,head=ht))
 # Avoid steps at eaves. Raise each uppermost cell edge to its measured profile.
 for col in range(mask.shape[1]):
  ids=np.flatnonzero(mask[:,col])
  if len(ids) and abs(ze[ids[-1]+1]-cap[col])<.3:
   baseZ[ids[-1]+1,col:col+2]=cap[col:col+2]
 D=sample(mid,U,baseZ);T=sample(thick,U,baseZ)
 if name=='S':
  # Follow the sparse outer face separately from internal linings and roof returns.
  def prior(u,z):
   return -5.730-.006*u+.019*z
  bu,bz,delta=b.T;by=v0+(v1-v0)*(bu-lo)/(hi-lo)+delta
  resid=by-prior(bu,bz);exclude=(bu>-1.56)&(bu<1.38)&(bz<3.66)
  fields=[]
  for offset,gate in [(0,.125),(.28,.13)]:
   use=(abs(resid-offset)<gate)&~exclude
   fld=binned_statistic_2d(bz[use],bu[use],resid[use]-offset,'median',bins=[z,u]).statistic
   fields.append(prior(U,baseZ)+offset+sample(smooth(fld,3.0),U,baseZ))
  # Opening has inclined jamb returns over a recessed portal bay.
  recess=np.interp(U,[-6,-1.42,-1.05,.79,1.18,9],[0,0,.61,.61,0,0])*np.clip((3.62-baseZ)/.14,0,1)
  front=fields[0]+recess
  back=np.maximum(fields[1],front+.12)
  T=back-front;D=(front+back)/2-(v0+(v1-v0)*(U-lo)/(hi-lo))

 if name not in ('S','N'):
  from fitting import pair_patch
  knots=[lo,hi] if name not in ('W','E') else [lo,-1.73,2.07,hi]
  if name=='I07':knots=[lo,3.16,5.76,hi]
  for l,r in zip(knots,knots[1:]):
   for bot,ht in [(-.25,3.62),(3.62,9.41)]:
    fit=pair_patch(b,l,r,bot,ht,0,.10)
    if fit:
     use=(U>=l-1.e-6)&(U<=r+1.e-6)&(Z>=bot)&(Z<ht)
     fn,width=fit;D[use]=fn(U[use],baseZ[use]);T[use]=width
    # Optimise a small, bounded set of bay controls. Score both the main wall and the upper tail.
    from scipy.optimize import minimize
    if fit and name.startswith('I'):
     sel=(b[:,0]>=l)&(b[:,0]<=r)&(b[:,1]>bot+.10)&(b[:,1]<ht-.10)
     bx=b[sel];bx=bx[::max(1,len(bx)//2400)]
     if len(bx)>90:
      ux,hx,depth=bx.T
      ku=np.linspace(l,r,3 if r-l>3.2 else 2);kz=np.array([bot,(ht+bot)/2,ht])
      M=(interp_basis(ux,ku)[:,:,None]*interp_basis(hx,kz)[:,None,:]).reshape(len(ux),-1)
      base=fn(ux,hx);cf=np.zeros(M.shape[1]+1);cf[-1]=width
      def loss(par):
       center=base+np.sum(M*par[:-1],axis=1);err=abs(abs(depth-center)-par[-1]/2)
       return np.mean(np.minimum(err,.18))*.22+np.quantile(err,.9)*.59+np.quantile(err,.965)*.19+.013*np.max(abs(par[:-1]))
      opt=minimize(loss,cf,method='Powell',bounds=[(-.09,.09)]*(len(cf)-1)+[(.045,.31)],options={'maxiter':4,'xtol':.0025,'ftol':.001})
      if opt.fun<loss(cf):
       D[use]=fn(U[use],baseZ[use])+surface(U[use],baseZ[use],ku,kz,opt.x[:-1].reshape(len(ku),-1));T[use]=opt.x[-1]

 if name in ('N','S'):
  # Shared station knots keep straight bay edges and distinguish paired faces from returns.
  primary,T=face(name,U,baseZ)
  left=primary.copy();right=primary+T
  def warped(u,z,side):
   u1=u.copy();z1=z.copy()
   for j,(l,r,bot,ht,typ) in enumerate(o):
    tag=f'{name}-{j+1:02}';target=reveals.get(tag)
    if target is None:continue
    a0,a1,b0,b1=target['faces'][side]
    wu=np.clip(1-np.maximum(l-u,u-r)/.18,0,1);wz=np.clip(1-np.maximum(bot-z,z-ht)/.18,0,1)
    u1+=wu*wz*np.interp(u,[l,r],[a0-l,a1-r]);z1+=wu*wz*np.interp(z,[bot,ht],[b0-bot,b1-ht])
   return u1,z1
  A,Az=warped(U,baseZ,0);B,Bz=warped(U,baseZ,1)
  vf=np.stack([A,left,Az],-1);vb=np.stack([B,right,Bz],-1)
  if name=='S':
   mask&=~((C>-1.36)&(C<1.20)&(H<3.43))
   # Shell around a recessed arch: cheeks, tapered soffit and the inner arch ring.
   # Draw the front aperture and the deeper masonry as serial, connected parts of S-01.
   def patch(code,v,dir):
    v=np.array(v,dtype=float);shell(code,'wall',v,v+np.array(dir),np.ones(tuple(q-1 for q in v.shape[:2]),bool))
   for edge,inner,sign in [(-1.36,-.999,-1),(1.20,.91,1)]:
    yf=face('S',np.array([edge]),np.array([1.6]))[0][0]
    patch('S-01-J'+('L' if sign<0 else 'R'),[[[edge,yf,-.12],[inner,-5.079,-.12]],[[edge,yf,3.43],[inner,-5.079,3.20]]],[sign*.075,0,0])
   patch('S-01-SOFFIT',[[[-1.36,-5.66,3.43],[1.2,-5.67,3.43]],[[-.999,-5.079,3.2],[.91,-5.079,3.20]]],[0,0,.09])
   # Intrados is sampled at the mid-depth, clear of plaster on both faces.
   sel=(a[:,0]>-.81)&(a[:,0]<.67)&(abs(a[:,1]+4.86)<.043)&(a[:,2]>1.69)&(a[:,2]<2.56)
   archdata=a[sel];xs=np.linspace(-.769,.620,41);top=[]
   for xx in xs:
    q=archdata[abs(archdata[:,0]-xx)<.019,2];top.append(np.median(q) if len(q)>4 else np.nan)
   top=np.array(top);top=np.interp(xs,xs[np.isfinite(top)],top[np.isfinite(top)]);top[[0,-1]]=1.78
   ux=np.r_[-1.0,xs,.91];zz=np.vstack([np.r_[-.13,-.13*np.ones(len(xs)),-.13],np.r_[1.78,top,1.78],np.full(len(ux),3.20)])
   X=np.broadcast_to(ux,zz.shape);Y=np.full_like(zz,-5.079);q=np.ones((2,len(ux)-1),bool);q[0,1:-1]=False
   shell('S-01-ARCH','wall',np.stack([X,Y,zz],-1),np.stack([X,Y+.37,zz],-1),q)
  shell(name,'wall',vf,vb,mask)
 else:
  shell(name,'wall',vv(w,U,baseZ,D-T/2),vv(w,U,baseZ,D+T/2),mask)
 # Two oblique faces by the lower opening persist in height, independently of the column-to-column wall.
 if name=='I07':
  for j,(l,r) in enumerate([(2.20,2.89),(3.29,3.91)]):
   sel=(b[:,0]>l)&(b[:,0]<r)&(b[:,1]>.05)&(b[:,1]<2.75)
   target=(-.19+.105*(b[:,0]-2.2)) if j==0 else (.20-.095*(b[:,0]-3.29))
   sel&=abs(b[:,2]-target)<.03
   panel=b[sel]
   if len(panel)<80:continue
   A=np.c_[np.ones(len(panel)),panel[:,0]-(l+r)/2,panel[:,1]-1.4];c=np.linalg.lstsq(A,panel[:,2],rcond=None)[0];zs=np.quantile(panel[:,1],[.03,.97]);X,Z=np.meshgrid([l,r],zs)
   dep=c[0]+c[1]*(X-(l+r)/2)+c[2]*(Z-1.4)
   shell(f'I07-PANEL{j+1}','panel',vv(w,X,Z,dep-.008),vv(w,X,Z,dep+.008),np.ones((1,1),bool))

 # Partition the residual surface by continuity in wall station and elevation.
 # Add only sustained vertical or horizontal runs on the solid part of the wall.
 if name in ('I01','I04','I05','I07','I11','I12','I15','I16'):
  centers0=(ue[:-1]+ue[1:])*.5;heights0=(ze[:-1]+ze[1:])*.5
  iu=np.clip(np.searchsorted(ue,b[:,0])-1,0,len(centers0)-1);iz=np.clip(np.searchsorted(ze,b[:,1])-1,0,len(heights0)-1)
  mc=(D[:-1,:-1]+D[1:,1:])*.5;tc=(T[:-1,:-1]+T[1:,1:])*.5
  for sign in [-1.,1.]:
   extra=sign*(b[:,2]-mc[iz,iu])-tc[iz,iu]/2;sel=(extra>.04)&(extra<.205)
   counts=np.histogram2d(b[sel,1],b[sel,0],bins=[ze,ue])[0];area=np.diff(ze)[:,None]*np.diff(ue)[None,:]
   occ=(counts>np.maximum(4,area*250))&mask
   for typ,num in [('column',0),('beam',1)]:
    structure=np.ones((7,1) if typ=='column' else (1,7))
    runs=nd.binary_opening(occ,structure=structure);lab,n=nd.label(runs)
    for comp_i,sl in enumerate(nd.find_objects(lab)):
     if not sl:continue
     sr,su=sl;smask=lab==comp_i+1;ww=ue[su.stop]-ue[su.start];hh=ze[sr.stop]-ze[sr.start]
     if typ=='column' and not (.05<ww<.55 and hh>.80 and hh>2.8*ww):continue
     if typ=='beam' and not (.08<hh<.9 and ww>1.0 and ww>2.7*hh):continue
     data=extra[sel&smask[iz,iu]]
     if len(data)<60:continue
     width=np.median(data);front=D+sign*T/2;back=front+sign*width
     # Fit a single prismatic projection to this run; missing host cells remain open.
     rect=np.zeros_like(mask);rect[sl]=mask[sl]
     shell(f'{name}-{typ.upper()}{int(sign):+}-{comp_i}',typ,vv(w,U,baseZ,front),vv(w,U,baseZ,back),rect)
     occ[smask]=False

 def bar(code,l,r,bot,ht,kind):
  A,B=np.meshgrid([l,r],[bot,ht]);d=sample(mid,A,B)
  if name=='S':
   front,th=face(name,A,B);d=front+(np.full_like(front,.053) if code.startswith('S-02') else th*.46)-(v0+(v1-v0)*(A-lo)/(hi-lo))
  shell(code,kind,vv(w,A,B,d-.021),vv(w,A,B,d+.021),np.ones((1,1),bool))
 for j,(l,r,bot,ht,typ) in enumerate(o):
  if typ not in ('lattice','sash'):continue
  code=f'{name}-{j+1:02}';sw=.045
  for m,(p,q,x,y) in enumerate([(l,l+sw,bot,ht),(r-sw,r,bot,ht),(l+sw,r-sw,ht-sw,ht),(l+sw,r-sw,bot,bot+sw)]):bar(code+'-F'+str(m+1),p,q,x,y,'frame')
  if typ=='lattice':
   for i,s in enumerate(np.linspace(l,r,6)[1:-1]):bar(code+'-V'+str(i+1),s-.014,s+.014,bot,ht,'frame')
   for i,s in enumerate(np.linspace(bot,ht,7)[1:-1]):bar(code+'-H'+str(i+1),l,r,s-.014,s+.014,'frame')
for w in walls[:25]:meshwall(w)
def terrain(name,kind,poly,zlim,step,thick,exclude=None):
 poly=np.array(poly);x=grid(min(poly[:,0]),max(poly[:,0]),step,[]);y=grid(min(poly[:,1]),max(poly[:,1]),step,[]);X,Y=np.meshgrid(x,y);C,H=np.meshgrid((x[1:]+x[:-1])/2,(y[1:]+y[:-1])/2)
 mask=MPath(poly).contains_points(np.c_[C.ravel(),H.ravel()],radius=1e-6).reshape(C.shape)
 if exclude:
  for l,r,bot,ht in exclude:mask&=~((C>l)&(C<r)&(H>bot)&(H<ht))
 sel=(a[:,2]>zlim[0])&(a[:,2]<zlim[1])&(a[:,0]>=x[0])&(a[:,0]<=x[-1])&(a[:,1]>=y[0])&(a[:,1]<=y[-1]);b=a[sel]
 val=binned_statistic_2d(b[:,1],b[:,0],b[:,2],'median',bins=[y,x]).statistic
 val[~mask]=np.nan;G=smooth(val,.72 if kind=='roof' else 1.2);zz=nd.map_coordinates(G,[np.arange(len(y))[:,None]*np.ones_like(X)-.5,np.arange(len(x))[None,:]*np.ones_like(X)-.5],order=1,mode='nearest')
 shell(name,kind,np.stack([X,Y,zz],-1),np.stack([X,Y,zz-thick],-1),mask)
main=[(-5.4,-5.33),(8.53,-5.42),(8.27,7.53),(-6.99,7.17)]
ann=[(8.31,6.37),(12.35,6.41),(12.40,9.13),(8.90,9.13),(8.89,7.49),(8.31,7.49)]
# Roof strips follow the traced eaves and both measured ridges.
from scipy.spatial import cKDTree
def roof_strip(name,ys,west,east,cut,step=.16):
 yy=np.linspace(ys[0],ys[1],int((ys[1]-ys[0])/step)+1)
 xx=np.linspace(0,1,int(max(east[0]-west[0],east[1]-west[1])/step)+1)
 T,Y=np.meshgrid(xx,yy);L=np.interp(Y,ys,west);R=np.interp(Y,ys,east);X=L+T*(R-L)
 # Sample roof between cross walls. Local upper quantiles keep underside fittings out of the roof plane.
 b=a[(a[:,2]>5.92)&(a[:,2]<9.18)&(a[:,1]>-5.23)&(a[:,1]<7.21)]
 sel=np.ones(len(b),bool)
 for boundary in [-1.74,2.08,5.66,3.15,-2.73]:sel&=abs(b[:,1]-boundary)>.17
 b=b[sel];tree=cKDTree(b[:,:2]);query=np.c_[X.ravel(),Y.ravel()];query[:,1]=np.clip(query[:,1],-5.05,7.03);dist,ids=tree.query(query,k=80)
 Z=np.percentile(b[ids,2],80,axis=1).reshape(X.shape);Z=nd.median_filter(Z,3)+.12
 Z=nd.gaussian_filter(Z,(1.8,.45))
 if name=='R01a':Z[:,0]=2*Z[:,2]-Z[:,4];Z[:,1]=(Z[:,0]+Z[:,2])/2
 if name=='R01d':Z[:,-1]=2*Z[:,-3]-Z[:,-5];Z[:,-2]=(Z[:,-1]+Z[:,-3])/2
 mask=np.ones((len(yy)-1,len(xx)-1),bool)
 if cut:
  C=(X[1:,1:]+X[:-1,:-1])/2;H=(Y[1:,1:]+Y[:-1,:-1])/2
  mask&=~((C>-.53)&(C<.48)&(H>-1.25)&(H<1.96))
 shell(name,'roof',np.stack([X,Y,Z],-1),np.stack([X,Y,Z-.12],-1),mask)
roof_strip('R01a',[-5.25,7.22],[-5.44,-7.08],[-3.69,-4.15],False)
roof_strip('R01b',[-5.25,7.22],[-3.69,-4.15],[.04,.04],True)
roof_strip('R01c',[-5.25,7.22],[.04,.04],[5.02,4.85],True)
roof_strip('R01d',[-5.25,7.22],[5.02,4.85],[8.58,8.36],False)

# Fit the annex mono-pitch to measured roof strips, retaining the setbacks at the shared wall.
X,Y=np.meshgrid(np.linspace(8.33,12.56,26),np.linspace(6.09,9.94,25));C,H=(X[1:,1:]+X[:-1,:-1])/2,(Y[1:,1:]+Y[:-1,:-1])/2
samples=[]
for y in np.arange(6.46,9.78,.12):
 b=a[(a[:,0]>9.3)&(a[:,0]<12.0)&(abs(a[:,1]-y)<.04)&(abs(a[:,2]-(7.81-.39*y))<.19)]
 if len(b)>15:samples.append([y,np.median(b[:,2])])
coef=np.polyfit(*np.array(samples).T,1);Z=np.polyval(coef,Y)+.09
shell('R02','roof',np.stack([X,Y,Z],-1),np.stack([X,Y,Z-.09],-1),~((C<8.80)&(H>7.52)))
terrain('F01','floor',main,(-.28,.35),.32,.10)
terrain('F02','floor',main,(3.565,3.725),.23,.12,[(-1.52,1.75,-2.67,3.11),(2.82,5.80,6.40,7.32)])
terrain('F03','floor',ann,(.05,.36),.22,.10)
# Keep interior wall heads below the roof skin at their observed station.
rv=np.concatenate([v for ob,(v,f) in zip(catalog,parts) if ob['id'].startswith('R01')])
tree=cKDTree(rv[:,:2])
for ob,(v,f) in zip(catalog,parts):
 if (ob['id'].startswith('I') or ob['id'] in ['E','W']) and ob['kind']=='wall':
  d,idx=tree.query(v[:,:2],k=6);cap=np.median(rv[idx,2],axis=1)-.065
  v[:,2]=np.minimum(v[:,2],cap)
# Recover stair treads from the local horizontal clusters. Only the flight with consistent returns is included.
steps=[]
for x0 in np.arange(2.84,7.22,.025):
 b=a[(abs(a[:,0]-x0)<.019)&(a[:,1]>6.57)&(a[:,1]<7.13)]
 z0=3.48-.78*(x0-2.94)
 z=b[abs(b[:,2]-z0)<.23,2]
 if len(z)>6:steps.append((x0,np.median(z)))
sx,sz=np.array(steps).T;sz=nd.median_filter(sz,5)
plateaus=np.split(np.arange(len(sz)),np.flatnonzero(abs(np.diff(sz))>.075)+1)
for j,ids in enumerate(plateaus):
 if len(ids)<3:continue
 l=sx[ids[0]]-.0125;r=sx[ids[-1]]+.0125;h=np.median(sz[ids]);X,Y=np.meshgrid([l,r],[6.45,7.25]);Z=np.ones_like(X)*h
 shell('T'+str(j+1).zfill(2),'stair',np.stack([X,Y,Z],-1),np.stack([X,Y,Z-.185],-1),np.ones((1,1),bool))
# Isolated cross sections persistent at several elevations: reconstruct measured post envelopes.
for cid,(x0,y0,z0,z1) in enumerate([(-3.84,5.64,.15,3.60),(-3.86,5.75,3.75,7.16),(-2.89,5.75,3.75,6.43),(-1.77,5.77,3.75,6.45),(3.025,6.22,3.78,6.14)],1):
 b=a[(abs(a[:,0]-x0)<.21)&(abs(a[:,1]-y0)<.21)&(a[:,2]>z0-.12)&(a[:,2]<z1+.12)]
 rings=[];angles=np.arange(12)*np.pi/6
 for ht in np.linspace(z0,z1,int((z1-z0)/.24)+1):
  pts=b[abs(b[:,2]-ht)<.12,:2]
  if len(pts)<15:continue
  center=np.median(pts,axis=0);d=pts-center;angle=np.arctan2(d[:,1],d[:,0]);rad=np.linalg.norm(d,axis=1);r=[]
  for theta in angles:
   qq=rad[abs(np.angle(np.exp(1j*(angle-theta))))<.34];r.append(np.percentile(qq,82) if len(qq)>3 else np.percentile(rad,70))
  r=np.clip(r,.045,.20);rings.append(np.c_[center[0]+r*np.cos(angles),center[1]+r*np.sin(angles),np.full(len(r),ht)])
 if len(rings)<2:continue
 faces=[]
 for row in range(len(rings)-1):
  for j in range(12):
   l=row*12+j;r=row*12+(j+1)%12;faces.extend([[l,r,l+12],[r,r+12,l+12]])
 for j in range(1,11):faces.extend([[0,j+1,j],[(len(rings)-1)*12,(len(rings)-1)*12+j,(len(rings)-1)*12+j+1]])
 add('C'+str(cid).zfill(2),'column',np.concatenate(rings),faces)

# Detect persistent semicircular projections; never include them in wall thickness.
from scipy.optimize import least_squares
postlog=[]
for wall_id,stations in [('N',[-6.68,-4.95,-3.89,-2.90,-1.78,1.67,2.93,4.76,5.93,6.74,7.99]),('S',[-5.30,-3.78,-1.61,1.84,3.21,5.03,6.97,8.23])]:
 w=next(q for q in walls if q[0]==wall_id);raw=section(w);x,z,dd=raw.T;y=np.interp(x,w[2:4],w[4:6])+dd
 sg=-1 if wall_id=='N' else 1
 for story,(z0,z1) in enumerate([(-.08,3.40),(3.70,6.55)],1):
  for si,x0 in enumerate(stations):
   samples=[]
   for ht in np.arange(z0+.28,z1,.37):
    sel=(abs(x-x0)<.205)&(abs(z-ht)<.045);xx,zz,yy=x[sel],z[sel],y[sel]
    if len(xx)<20:continue
    primary,t=face(wall_id,xx,zz);inner=primary if wall_id=='N' else primary+t
    offset=(yy-inner)*sg;ok=(offset>.032)&(offset<.27);dx=xx[ok]-x0;dy=offset[ok]
    if len(dx)<15 or np.ptp(dx)<.105:continue
    def residual(p):return np.hypot(dx-p[0],dy-p[1])-p[2]
    fit=least_squares(residual,[0,.075,.105],bounds=([-.14,-.025,.055],[.14,.17,.16]),loss='soft_l1',f_scale=.008)
    e=abs(residual(fit.x))
    if np.median(e)<.018 and np.mean(e<.026)>.63:samples.append([ht,*fit.x])
   if len(samples)<4 or samples[-1][0]-samples[0][0]<1.0:continue
   q=np.array(samples);rad=np.median(q[:,3]);data=q[abs(q[:,3]-rad)<.041]
   if len(data)<3:continue
   zz=np.linspace(max(z0,q[0,0]-.25),min(z1,q[-1,0]+.25),9)
   cx=x0+np.polyval(np.polyfit(data[:,0],data[:,1],1),zz);p,t=face(wall_id,cx,zz)
   cy=(p if wall_id=='N' else p+t)+sg*np.median(data[:,2])
   ang=np.arange(20)*np.pi/10;v=np.stack(np.broadcast_arrays(cx[:,None]+rad*np.cos(ang),cy[:,None]+rad*np.sin(ang),zz[:,None]),-1);f=[]
   for j in range(8):
    for k in range(20):
     l=j*20+k;r=j*20+(k+1)%20;f.extend([[l,r,r+20],[l,r+20,l+20]])
   for k in range(1,19):f.extend([[0,k+1,k],[160,160+k,161+k]])
   name=f'{wall_id}-P{si+1:02}-L{story}';add(name,'column',v,f);postlog.append(dict(id=name,wall=wall_id,storey=story,radius=round(rad,3),sections=len(samples)))
Path('posts.json').write_text(json.dumps(postlog))

# Window infill clusters must have planar support within the reveal and enough area for a persistent member.
from skimage.morphology import binary_closing,remove_small_objects
fill_log=[];rng=np.random.default_rng(213)
for span in openings:
 if span['host']!='S' or span['type']=='arch':continue
 ident=span['id'];l,r,bottom,head=[span[i] for i in ['lo','hi','sill','head']]
 pick=(a[:,0]>l+.018)&(a[:,0]<r-.018)&(a[:,2]>bottom+.02)&(a[:,2]<head-.02)&(a[:,1]>-5.9)&(a[:,1]<-4.84)
 b=a[pick];p,t=face('S',b[:,0],b[:,2]);ratio=(b[:,1]-p)/t;b=b[(ratio>.035)&(ratio<1.05)]
 for j in range(3):
  if len(b)<110:break
  trial=b[rng.choice(len(b),min(len(b),2800),replace=False)];X=np.c_[trial[:,0]-(r+l)/2,trial[:,2]-(head+bottom)/2,np.ones(len(trial))];bestcount=0
  for _ in range(110):
   ix=rng.choice(len(X),3,replace=False)
   try:c=np.linalg.solve(X[ix],trial[ix,1])
   except np.linalg.LinAlgError:continue
   if max(abs(c[:2]))>.8:continue
   er=abs(np.sum(X*c,axis=1)-trial[:,1]);cnt=np.count_nonzero(er<.018)
   if cnt>bestcount:bestcount=cnt;bestc=c
  if bestcount<55:break
  X=np.c_[b[:,0]-(r+l)/2,b[:,2]-(head+bottom)/2,np.ones(len(b))];y=b[:,1]
  for _ in range(3):
   keep=abs(np.sum(X*bestc,axis=1)-y)<.022
   if keep.sum()<50:break
   bestc=np.linalg.lstsq(X[keep],y[keep],rcond=None)[0]
  points=b[keep];b=b[~keep]
  u=np.linspace(l,r,int((r-l)/.035)+1);z=np.linspace(bottom,head,int((head-bottom)/.035)+1);occ=np.histogram2d(points[:,2],points[:,0],bins=(z,u))[0]
  density=nd.gaussian_filter(occ,.72);mask=density>max(.7,np.percentile(density,80)*.12);mask=remove_small_objects(mask,min_size=12)
  if mask.sum()<20:continue
  if j>0 and mask.mean()<.48:continue
  if ident=='S-08':continue
  if ident=='S-02':
   face0,_=face('S',np.array([(l+r)/2]),np.array([(head+bottom)/2]))
   if bestc[2]-face0[0]<.12:continue
  # Use the enclosing rectangle only for a panel observed across its width and height.
  if ident in ('S-05','S-06') or (ident!='S-02' and mask.mean()>.56):
   rr,cc=np.where(mask)
   if len(rr):
    lo1,hi1=np.percentile(rr,[2,98]);lo2,hi2=np.percentile(cc,[2,98])
    region=np.zeros_like(mask);region[int(lo1):int(hi1)+1,int(lo2):int(hi2)+1]=True
    if (mask&region).sum()/max(1,region.sum())>.62:mask=region
  # Consolidate a coherent sheet, keep perforations and unobserved parts open.
  Z,U=np.meshgrid(z,u,indexing='ij');Y=bestc[2]+bestc[0]*(U-(l+r)/2)+bestc[1]*(Z-(head+bottom)/2)
  name=ident+'-LEAF'+str(j+1);shell(name,'panel',np.stack([U,Y-.009,Z],-1),np.stack([U,Y+.009,Z],-1),mask)
  fill_log.append(dict(id=name,hostOpening=ident,support=len(points),fraction=round(mask.mean(),2)))
# Normal-depth returns projecting into the room: a thin leaf is distinct from the masonry reveal.
for o in [q for q in openings if q['host']=='N']:
 for hand,hinge in enumerate([o['lo'],o['hi']]):
  ids=(abs(a[:,0]-hinge)<.45)&(a[:,2]>o['sill']+.025)&(a[:,2]<o['head']-.025)&(a[:,1]>6.65)&(a[:,1]<7.75)
  b=a[ids];pp,tt=face('N',b[:,0],b[:,2]);rel=pp-b[:,1];pool=b[(rel>.055)&(rel<.40)]
  if len(pool)<130:continue
  q=pool[:,0:2];best=0
  for _ in range(75):
   i,j=rng.choice(len(q),2,replace=False);u=q[j]-q[i];mag=np.linalg.norm(u)
   if mag<.11:continue
   u=u/mag
   if abs(u[1])<.33:continue
   nor=np.array([-u[1],u[0]]);dl=abs(np.sum((q-q[i])*nor,axis=1));sel=dl<.016
   if sel.sum()>best:best=sel.sum();hit=sel
  if best<85:continue
  q=pool[hit];cen=np.median(q[:,:2],axis=0);_,_,axes=np.linalg.svd(q[:,:2]-cen,full_matrices=False);axis=axes[0];nor=np.array([-axis[1],axis[0]]);s=np.sum((q[:,:2]-cen)*axis,axis=1);l,r=np.quantile(s,[.025,.975]);z0,z1=np.quantile(q[:,2],[.025,.975])
  if r-l<.15 or z1-z0<.35:continue
  X,Z=np.meshgrid([l,r],[z0,z1]);xy=cen+X[...,None]*axis;v=np.dstack([xy,Z]);dv=np.r_[nor*.016,0]
  shell(o['id']+'-LEAF'+str(hand+1),'frame',v-dv*.5,v+dv*.5,np.ones((1,1),bool))

Path('fills.json').write_text(json.dumps(fill_log))

# Where inward returns persist horizontally, model the projecting beam separately.
beamlog=[]
for wid in ['S','N']:
 b=section(next(w for w in walls if w[0]==wid));w=next(w for w in walls if w[0]==wid);x,z,dd=b.T;Y=np.interp(x,w[2:4],w[4:6])+dd
 p,t=face(wid,x,z);inner=p if wid=='N' else p+t;sg=-1 if wid=='N' else 1;depth=(Y-inner)*sg
 knots=params[wid][0]['U']
 for si,(l,r) in enumerate(zip(knots,knots[1:])):
  for story,(bot,ht) in enumerate([(2.40,3.69),(6.02,7.22)],1):
   if wid=='S' and story==1 and l<0 and r>0:continue
   use=(x>l+.12)&(x<r-.12)&(z>bot)&(z<ht)&(depth>.07)&(depth<.255)
   if use.sum()<90:continue
   zz=np.arange(bot,ht+.036,.035);uu=np.linspace(l+.12,r-.12,max(5,int((r-l)/.20)))
   hist=np.histogram2d(z[use],x[use],bins=[zz,uu])[0];support=(hist>1).mean(1)
   lab,n=nd.label(nd.binary_closing(support>.28,iterations=1));runs=nd.find_objects(lab)
   if not runs:continue
   reg=max(runs,key=lambda it:it[0].stop-it[0].start)[0];bottom=zz[reg.start];top=zz[reg.stop]
   if top-bottom<.12:continue
   bsel=use&(z>bottom)&(z<top);projection=np.percentile(depth[bsel],72)
   us=np.linspace(l,r,max(4,int((r-l)/.35)));U,Z=np.meshgrid(us,[bottom,top]);fp,T=face(wid,U,Z);yy=fp if wid=='N' else fp+T
   label=f'{wid}-B{si+1:02}-L{story}';shell(label,'beam',np.stack([U,yy,Z],-1),np.stack([U,yy+sg*projection,Z],-1),np.ones((1,len(us)-1),bool))
   beamlog.append(dict(id=label,wall=wid,bottom=round(bottom,3),top=round(top,3),depth=round(projection,3)))
Path('beams.json').write_text(json.dumps(beamlog))

vs=[];fs=[];regions=[];nt=nv=0
for obj,(v,f) in zip(catalog,parts):
 vs.append(v);fs.append(f+nv);regions.append([nt,len(f),obj['id'],obj['kind']]);nv+=len(v);nt+=len(f)
np.savez_compressed('semantic.npz',v=np.concatenate(vs),f=np.concatenate(fs))
Path('parts.json').write_text(json.dumps(regions));Path('open.json').write_text(json.dumps(openings))
print(len(parts),nv,nt,len(openings))
