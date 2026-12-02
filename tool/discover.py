import json
import os
os.environ.setdefault('OMP_NUM_THREADS','3')
from pathlib import Path
import numpy as np
import laspy
from geometry import prepare,levels_from_points,detect,form_wall,make_wall,slabs_roof
from artifacts import export,drawings,plt

def read(source,scale):
    rng=np.random.default_rng(712);points=[];colors=[]
    with laspy.open(source) as f:
        n=f.header.point_count;ratio=min(1,650000/max(n,1))
        origin=f.header.mins.copy()
        for b in f.chunk_iterator(500000):
            ids=rng.random(len(b))<ratio
            points.append((np.column_stack([np.asarray(b.x)[ids],np.asarray(b.y)[ids],np.asarray(b.z)[ids]])-origin)*scale)
            if 'red' in b.point_format.dimension_names:colors.append(np.column_stack([b.red[ids],b.green[ids],b.blue[ids]]))
            else:colors.append(np.full((ids.sum(),3),140))
    xyz=np.concatenate(points);rgb=np.concatenate(colors)
    if len(xyz)<1200:raise ValueError('有效点数不足 1200，无法分出建模与复核样本。')
    rgb=(rgb/(256 if rgb.max()>255 else 1)).astype('u1');order=rng.permutation(len(xyz))
    return xyz[order],rgb[order],origin

def compare(w,label,points):
    s=w['w'];u=np.einsum('ij,j->i',points[:,:2],s['direction']);r=np.einsum('ij,j->i',points[:,:2],s['normal'])-s['base']-s['slope']*points[:,2]
    select=(u>=s['lo'])&(u<=s['hi'])&(points[:,2]>=s['z0'])&(points[:,2]<=s['z1'])
    band=abs(r)<.1
    if s['pair'] is not None:band|=abs(r-s['pair'])<.085
    take=select&band
    if take.sum()<15:return None
    err=r[take]-np.interp(u[take],w['us'],w['variants'][label]);dist=abs(err)
    if s['pair'] is not None:dist=np.minimum(dist,abs(err-s['pair']))
    return np.quantile(dist,[.50,.90]).tolist()

def run(source,scale,dest,cfg):
    points,colors,origin=read(source,scale);n=len(points);train,val,blind=np.split(points,[int(.7*n),int(.85*n)])
    p,norm=prepare(train);levels=levels_from_points(p,norm);walls=[]
    for i,guide in enumerate(detect(p,norm,levels)):
        wall=form_wall(guide,i+1,train,val)
        if wall:walls.append(wall)
    if not walls:raise ValueError('未提取到有切片证据的墙段。请检查输入范围、竖直轴与单位。')
    focus=max(walls,key=lambda w:w['w']['hi']-w['w']['lo'])
    fig,axes=plt.subplots(3,1,figsize=(9,6),sharex=True,sharey=True)
    guide=focus['w'];q=guide['data'];u=np.einsum('ij,j->i',q[:,:2],guide['direction']);r=np.einsum('ij,j->i',q[:,:2],guide['normal'])-guide['base']-guide['slope']*q[:,2]
    for ax,(label,curve) in zip(axes,focus['variants'].items()):
        ax.scatter(u,r,s=1,alpha=.25);ax.plot(focus['us'],curve,color='darkred')
        if guide['pair'] is not None:ax.plot(focus['us'],curve+guide['pair'],color='darkred')
        ax.set_ylabel(label+' (m)')
    axes[-1].set_xlabel('Along wall (m)');fig.suptitle(focus['name']+' | wall-normal offsets');fig.tight_layout()
    preview=dest/'候选墙线对照.png';fig.savefig(preview);plt.close(fig)
    from vision import optional_review
    advice=optional_review(cfg,preview,list(focus['variants']))
    parts=[];records=[]
    for w in walls:
        best='straight';rounds=[]
        for label in ['balanced','smooth']:
            a=compare(w,best,val);b=compare(w,label,val)
            accept=a is not None and b is not None and b[1]<a[1]-.0002 and b[0]<=a[0]+.001
            rounds.append(dict(previous=best,candidate=label,accepted=accept,previous_m=a,candidate_m=b))
            if accept:best=label
        base=compare(w,'straight',blind);test=compare(w,best,blind)
        rollback=base is None or test is None or test[1]>base[1]+.001 or test[0]>base[0]+.001
        if rollback:best='straight'
        parts.append(make_wall(w,best));records.append(dict(wall=w['name'],rounds=rounds,blindBaseline_m=base,blindProposal_m=test,rollback=rollback,exported=best))
    parts+=slabs_roof(p,norm,levels);stride=max(1,len(points)//140000)
    export(dest,parts,levels,origin,scale,points[::stride],colors[::stride]);drawings(dest,parts,points[::stride],levels)
    audit=dict(status='自动候选，需人工核查',source=str(source),levelsLocalMeters=levels,sourceOrigin=origin.tolist(),metersPerSourceUnit=scale,
               split=dict(fit=len(train),validation=len(val),independentCheck=len(blind)),metric='in-band face distance P50/P90, meters; excludes missing parts',walls=records,vision=advice)
    (dest/'复核记录.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
