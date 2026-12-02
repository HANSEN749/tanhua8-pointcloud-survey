"""Geometry extraction for previously unseen, vertically registered architectural surveys."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
import open3d as od

@dataclass
class Part:
    name: str
    kind: str
    level: int
    vertices: np.ndarray
    triangles: np.ndarray
    extra: dict

def triangulate_shell(front,back,mask):
    grid=np.arange(front.shape[0]*front.shape[1]).reshape(front.shape[:2])
    corners=[grid[:-1,:-1],grid[:-1,1:],grid[1:,1:],grid[1:,:-1]]
    q=np.stack([c[mask] for c in corners],1);n=grid.size
    faces=[q[:,[0,1,2]],q[:,[0,2,3]],q[:,[0,2,1]]+n,q[:,[0,3,2]]+n]
    pad=np.pad(mask,1)
    for i,other in enumerate([pad[:-2,1:-1],pad[1:-1,2:],pad[2:,1:-1],pad[1:-1,:-2]]):
        boundary=mask&~other;l=corners[i][boundary];r=corners[(i+1)%4][boundary]
        faces.extend([np.c_[l,l+n,r+n],np.c_[l,r+n,r]])
    f=np.concatenate(faces);ids,indices=np.unique(f,return_inverse=True)
    vertices=np.concatenate([front.reshape(-1,3),back.reshape(-1,3)])[ids]
    return vertices.astype('f4'),indices.reshape(-1,3).astype('i4')

def levels_from_points(p,normals):
    flat=p[abs(normals[:,2])>.935]
    if len(flat)<30:raise ValueError('水平面证据不足，无法可靠判层。请检查点云竖直轴。')
    bins=np.arange(p[:,2].min()-.055,p[:,2].max()+.12,.065)
    ids=np.floor(flat[:,:2]/.35).astype('i4')
    def count(points_xy,idx):
        records=np.unique(np.column_stack([points_xy,idx]),axis=0)
        return np.bincount(records[:,-1],minlength=len(bins))
    h=count(ids,np.clip(np.searchsorted(bins,flat[:,2])-1,0,len(bins)-1))
    sm=nd.gaussian_filter1d(h.astype(float),.8);peaks=find_peaks(sm,distance=12)[0]
    if sm[0]>sm[1]:peaks=np.r_[0,peaks]
    wall=p[abs(normals[:,2])<.28];valid=[]
    for i in sorted(peaks,key=lambda i:-sm[i]):
        z=bins[i]+.0325
        if sm[i]<max(8,sm.max()*.16) or len(wall[(wall[:,2]>z+.45)&(wall[:,2]<z+1.5)])<max(55,len(wall)*.025):continue
        if any(abs(z-q)<1.85 for q in valid):continue
        nearby=flat[abs(flat[:,2]-z)<.095,2];valid.append(round(float(np.median(nearby)),3))
    if not valid:raise ValueError('没有识别到有足够墙体支持的楼层。')
    return sorted(valid)

def prepare(sample):
    od.utility.random.seed(27)
    scale=max(.065,np.linalg.norm(np.ptp(sample,0))/650)
    pc=od.geometry.PointCloud(od.utility.Vector3dVector(sample.astype(float))).voxel_down_sample(scale)
    pc.estimate_normals(od.geometry.KDTreeSearchParamHybrid(radius=scale*3.8,max_nn=45))
    return np.asarray(pc.points),np.asarray(pc.normals)

def detect(p,normals,levels):
    walls=[]
    for floor,z0 in enumerate(levels):
        z1=levels[floor+1] if floor+1<len(levels) else np.quantile(p[:,2],.998)
        sel=(p[:,2]>z0+.12)&(p[:,2]<z1-.06)&(abs(normals[:,2])<.30)
        pool=p[sel];nn=normals[sel];initial=len(pool)
        for _ in range(70):
            if len(pool)<max(85,initial*.003):break
            cloud=od.geometry.PointCloud(od.utility.Vector3dVector(pool))
            plane,ind=cloud.segment_plane(.058,3,240);n3=np.array(plane[:3]);lateral=np.linalg.norm(n3[:2])
            if len(ind)<max(72,initial*.002):break
            if lateral<.95:
                pool=np.delete(pool,ind,axis=0);nn=np.delete(nn,ind,axis=0);continue
            normal=n3[:2]/lateral;direction=np.array([normal[1],-normal[0]])
            slope=-n3[2]/lateral;base=-plane[3]/lateral
            station=np.einsum('ij,j->i',pool[:,:2],direction);res=np.einsum('ij,j->i',pool[:,:2],normal)-base-slope*pool[:,2]
            oriented=abs(np.einsum('ij,j->i',nn[:,:2],normal))>.90
            core=(abs(res)<.085)&oriented
            if core.sum()<70:
                pool=np.delete(pool,ind,axis=0);nn=np.delete(nn,ind,axis=0);continue
            seq=np.sort(station[core]);groups=np.split(seq,np.flatnonzero(np.diff(seq)>.65)+1)
            consumed=core.copy()
            for seq in groups:
                if len(seq)<70:continue
                lo,hi=seq.min(),seq.max()
                if hi-lo<.85:continue
                inside=(station>=lo-.05)&(station<=hi+.05)&oriented
                hist,edges=np.histogram(res[inside],np.arange(-.36,.361,.015))
                pk=find_peaks(nd.gaussian_filter1d(hist.astype(float),1.1))[0];pair=None
                for j in sorted(pk,key=lambda j:-hist[j]):
                    sep=edges[j]+.0075
                    if .08<abs(sep)<.34 and hist[j]>max(10,hist.max()*.20):
                        other=inside&(abs(res-sep)<.038)
                        if np.ptp(station[other])>.6*(hi-lo) and np.ptp(pool[other,2])>.6:
                            pair=float(np.median(res[other]));break
                local=inside&((abs(res)<.10) if pair is None else ((abs(res)<.10)|(abs(res-pair)<.07)))
                data=pool[local]
                if len(data)<80 or np.ptp(data[:,2])<.9:continue
                consumed|=local
                walls.append(dict(level=floor,lo=float(lo),hi=float(hi),z0=z0,z1=float(z1),normal=normal,direction=direction,
                                  base=float(base),slope=float(slope),pair=pair,data=data))
            pool=pool[~consumed];nn=nn[~consumed]
    return walls

def form_wall(w,number,sample,validation):
    n,s=w['normal'],w['direction'];lo,hi=w['lo'],w['hi'];base,slope=w['base'],w['slope'];side=w['pair']
    # Refit using raw points rather than letting display voxel size set the geometry.
    def coords(p):
        u=np.einsum('ij,j->i',p[:,:2],s);r=np.einsum('ij,j->i',p[:,:2],n)-base-slope*p[:,2]
        band=abs(r)<.10
        if side is not None:band|=abs(r-side)<.085
        use=(u>=lo)&(u<=hi)&(p[:,2]>=w['z0'])&(p[:,2]<=w['z1'])&band
        return u[use],p[use,2],r[use]
    u,z,r=coords(sample);vu,vz,vr=coords(validation)
    if len(r)<90 or len(vr)<15:return None
    step=np.clip((hi-lo)/90,.072,.17);ue=np.linspace(lo,hi,max(4,int((hi-lo)/step)+1))
    ze=np.linspace(w['z0'],w['z1'],max(5,int((w['z1']-w['z0'])/step)+1))
    h=np.histogram2d(z,u,bins=(ze,ue))[0];positive=h[h>0];obs=h>=max(1,min(4,np.quantile(positive,.3)*.35))
    mask=nd.binary_closing(np.pad(obs,2),iterations=2)[2:-2,2:-2]
    # Close sampling pinholes only. Keep large, supported voids and the actual wall silhouette.
    labels,num=nd.label(~mask);border=set(np.r_[labels[0],labels[-1],labels[:,0],labels[:,-1]])
    holes=[];name=f'L{w["level"]+1}-W{number:03}'
    for j,sl in enumerate(nd.find_objects(labels),1):
        if sl is None:continue
        rr,cc=sl;width=ue[cc.stop]-ue[cc.start];height=ze[rr.stop]-ze[rr.start]
        pixels=labels[sl]==j;area=pixels.sum()*step**2
        if area<.085 and j not in border:mask[labels==j]=True;continue
        if width>.28 and width<min(3.7,.85*(hi-lo)) and .32<height<3.4 and pixels.mean()>.67:
            # Windows have material on four sides. Doors may reach the lower boundary.
            surroundings=cc.start>0 and cc.stop<len(ue)-1 and rr.stop<len(ze)-1
            if not surroundings:continue
            sill=float(ze[rr.start]);head=float(ze[rr.stop]);kind='门形开口候选' if sill-w['z0']<.32 else '窗洞候选'
            holes.append(dict(id=f'{name}-O{len(holes)+1:02}',hostWall=name,type=kind,station=[float(ue[cc.start]),float(ue[cc.stop])],sill=sill,head=head))
    comp,num=nd.label(mask);sizes=np.bincount(comp.ravel());mask&=sizes[comp]>=max(12,mask.sum()*.012)
    if mask.sum()<25:return None
    ref=r.copy()
    if side is not None:ref-=np.where(abs(r-side)<abs(r),side,0)
    us=np.linspace(lo,hi,min(4,max(2,int((hi-lo)/3)+1)))
    q=[]
    for x in us:
        near=abs(u-x)<max(.32,(hi-lo)/(len(us)*1.5));q.append(float(np.median(ref[near])) if near.any() else 0)
    q=np.clip(q,-.070,.070);thickness=abs(side) if side is not None else .12
    variants={'straight':np.full(len(us),np.median(ref)),'smooth':q,'balanced':(q+np.median(ref))*.5}
    sign=np.sign(side) if side is not None else 1
    scores={}
    for label,fit in variants.items():
        delta=vr-np.interp(vu,us,fit);err=np.minimum(abs(delta),abs(delta-sign*thickness))
        scores[label]=[float(np.median(err)),float(np.quantile(err,.90))]
    return dict(name=name,w=w,ue=ue,ze=ze,mask=mask,us=us,variants=variants,scores=scores,holes=holes,
                thickness=thickness,sign=sign)
def make_wall(w,label):
    guide=w['w'];u,z=np.meshgrid(w['ue'],w['ze'])
    v=guide['base']+guide['slope']*z+np.interp(u,w['us'],w['variants'][label])
    xy=u[...,None]*guide['direction']+v[...,None]*guide['normal']
    f=np.dstack([xy,z]);b=f.copy();b[:,:,:2]+=guide['normal']*w['thickness']*w['sign']
    vert,tri=triangulate_shell(f,b,w['mask'])
    return Part(w['name'],'wall',guide['level'],vert,tri,dict(openings=w['holes'],thickness_m=w['thickness'],
                 thicknessEvidence='paired faces' if guide['pair'] is not None else 'single face, nominal backing',candidate=label))
def slabs_roof(p,normals,levels):
    parts=[];step=max(.18,max(np.ptp(p[:,:2],axis=0))/180);x=np.arange(p[:,0].min()-.02,p[:,0].max()+step,step);y=np.arange(p[:,1].min()-.02,p[:,1].max()+step,step)
    def layer(name,kind,level,sel,upper):
        b=p[sel];nx=len(x)-1;ny=len(y)-1
        if len(b)<25:return
        ix=np.clip(np.searchsorted(x,b[:,0])-1,0,nx-1);iy=np.clip(np.searchsorted(y,b[:,1])-1,0,ny-1)
        z=np.full((ny,nx),-np.inf);np.maximum.at(z,(iy,ix),b[:,2]);ok=np.isfinite(z)
        valid=nd.binary_closing(np.pad(ok,1),iterations=1)[1:-1,1:-1];cl,n=nd.label(valid);size=np.bincount(cl.ravel());valid&=size[cl]>=max(12,valid.sum()*.01)
        if not valid.any():return
        z=z[tuple(nd.distance_transform_edt(~ok,return_distances=False,return_indices=True))];z=nd.median_filter(z,3);Y,X=np.meshgrid(y,x,indexing='ij')
        z=nd.map_coordinates(z,np.array([(Y-y[0])/step-.5,(X-x[0])/step-.5]),order=1,mode='nearest')
        top=np.stack([X,Y,z],-1);back=top.copy();back[:,:,2]-=.10;v,f=triangulate_shell(top,back,valid)
        parts.append(Part(name,kind,level,v,f,dict(thicknessEvidence='nominal shell',openings=[])))
    for i,z in enumerate(levels):layer(f'L{i+1}-F01','floor',i,(abs(p[:,2]-z)<.15)&(abs(normals[:,2])>.88),False)
    layer('R01','roof',len(levels)-1,(p[:,2]>levels[-1]+1.5)&(abs(normals[:,2])>.53),True)
    return parts
