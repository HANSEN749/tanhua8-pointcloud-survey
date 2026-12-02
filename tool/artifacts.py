import base64
import gzip
import json
import struct
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
ROOT=Path(__file__).resolve().parent

def export(dest,parts,levels,origin,scale,points,colors):
    nodes=[dict(name='Building',rotation=[-.70710678,0,0,.70710678],children=[],extras=dict(sourceOrigin=origin.tolist(),metersPerSourceUnit=scale))]
    doc=dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=[0])],nodes=nodes,meshes=[],accessors=[],bufferViews=[])
    buf=bytearray()
    def append(arr,component,kind):
        view=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=len(buf),byteLength=arr.nbytes))
        acc=dict(bufferView=view,count=len(arr),componentType=component,type=kind)
        if kind=='VEC3':acc.update(min=arr.min(0).tolist(),max=arr.max(0).tolist())
        doc['accessors'].append(acc);buf.extend(arr.tobytes());return view
    for i,p in enumerate(parts):
        pos=append(p.vertices.astype('<f4'),5126,'VEC3');ix=append(p.triangles.flatten().astype('<u4'),5125,'SCALAR')
        doc['meshes'].append(dict(name=p.name,primitives=[dict(attributes=dict(POSITION=pos),indices=ix,material=0)]))
        nodes.append(dict(name=p.name,mesh=i,extras=dict(kind=p.kind,storey=p.level+1,**p.extra)))
    doc['materials']=[dict(doubleSided=True)]
    for i,z in enumerate(levels):
        nodes[0]['children'].append(len(nodes));nodes.append(dict(name=f'Storey {i+1}',extras=dict(elevation=z),children=[j+1 for j,p in enumerate(parts) if p.level==i]))
    for j,p in enumerate(parts):
        for hole in p.extra.get('openings',[]):
            nodes[j+1].setdefault('children',[]).append(len(nodes));nodes.append(dict(name=hole['id'],extras=hole))
    doc['buffers']=[dict(byteLength=len(buf))];encoded=json.dumps(doc,ensure_ascii=False).encode();encoded+=b' '*(-len(encoded)%4)
    glb=struct.pack('<4sII',b'glTF',2,28+len(encoded)+len(buf))+struct.pack('<I4s',len(encoded),b'JSON')+encoded+struct.pack('<I4s',len(buf),b'BIN\x00')+buf
    (dest/'建筑候选.glb').write_bytes(glb)
    page=(ROOT/'recipes/tanhua8/viewer.html').read_text().replace('探花巷8号','建筑自动候选').replace('窗框按可辨认边界示意','自动识别构件，洞口需现场核对')
    middle=(points.max(0)+points.min(0))*.5;size=max(2.,float(np.ptp(points,axis=0).max())*1.3)
    page=page.replace('2.5,2,3.7',','.join(map(str,middle))).replace('[19,20,19,19,13,13,13,13][i]',str(size)).replace('cam.far=160','cam.far='+str(size*9)).replace('multiplyScalar(40)','multiplyScalar('+str(size*3)+')').replace('Math.min(80,','Math.min('+str(size*6)+',')
    page=page.replace('1.45:5.12',f'{levels[0]+1.2}:{levels[min(1,len(levels)-1)]+1.2}').replace('Float32Array.from(new Int16Array(pt),x=>x*.001)','new Float32Array(pt)')
    if len(levels)==1:page=page.replace('<option>二层平面','<option disabled>二层平面')
    for key,data in [('MODEL_BIN',glb),('POINT_BIN',points.astype('<f4').tobytes()),('COLOR_BIN',colors.astype('u1').tobytes())]:
        page=page.replace(key,base64.b64encode(gzip.compress(data)).decode())
    (dest/'查看建筑候选.html').write_text(page.replace('THREE_SOURCE',(ROOT/'assets/three.js').read_text()))
    (dest/'构件关系.json').write_text(json.dumps(nodes,ensure_ascii=False,indent=2))

def drawings(dest,parts,points,levels):
    with PdfPages(dest/'平面与立面核查.pdf') as pdf:
        views=[('Floor '+str(i+1),0,1,z+1.2) for i,z in enumerate(levels)]
        views.extend([('Elevation '+name,ax,2,None) for name,ax in [('from -Y',0),('from +Y',0),('from -X',1),('from +X',1)]])
        for title,a,b,z in views:
            fig,ax=plt.subplots(figsize=(10,7))
            if z is not None:
                cloud=points[abs(points[:,2]-z)<.09];ax.scatter(cloud[:,a],cloud[:,b],s=.5,c='#378d9a',alpha=.5)
                for p in parts:
                    if p.kind!='wall':continue
                    tri=p.vertices[p.triangles];cut=tri[(tri[:,:,2].min(1)<=z)&(tri[:,:,2].max(1)>z)]
                    segments=[]
                    for face in cut:
                        ends=[]
                        for l,r in zip(face,np.roll(face,1,axis=0)):
                            if (l[2]<=z<r[2]) or (r[2]<=z<l[2]):ends.append((l+(r-l)*(z-l[2])/(r[2]-l[2]))[:2])
                        if len(ends)==2:segments.append(ends)
                    from matplotlib.collections import LineCollection
                    ax.add_collection(LineCollection(segments,colors='#714635',linewidths=.7))
            else:
                # Orthographic depth buffer for the scan and for the model, side by side.
                import open3d as od
                scene=od.t.geometry.RaycastingScene()
                for p in parts:scene.add_triangles(od.core.Tensor(p.vertices.astype('f4')),od.core.Tensor(p.triangles.astype('u4')))
                depth=1-a;sign=1 if '-' in title else -1
                low,high=points.min(0),points.max(0);step=max(high[a]-low[a],high[2]-low[2])/640
                U,Z=np.meshgrid(np.arange(low[a],high[a]+step,step),np.arange(low[2],high[2]+step,step))
                rays=np.zeros((*U.shape,6),'f4');rays[:,:,a]=U;rays[:,:,2]=Z;rays[:,:,depth]=(low[depth]-1 if sign==1 else high[depth]+1);rays[:,:,3+depth]=sign
                hits=scene.cast_rays(od.core.Tensor(rays))['t_hit'].numpy()
                ax.remove();aa,ab=fig.subplots(1,2,sharex=True,sharey=True);extent=[U.min(),U.max(),Z.min(),Z.max()]
                grid=np.full(U.shape,np.inf);ix=np.clip(np.rint((points[:,a]-U.min())/step).astype(int),0,U.shape[1]-1);iz=np.clip(np.rint((points[:,2]-Z.min())/step).astype(int),0,U.shape[0]-1)
                np.minimum.at(grid,(iz,ix),(points[:,depth]-rays[0,0,depth])*sign)
                for axx,img,t in [(aa,grid,'Scan'),(ab,hits,'Model')]:
                    axx.imshow(np.ma.masked_invalid(img),extent=extent,origin='lower',cmap='bone_r',vmin=1,vmax=high[depth]-low[depth]+1);axx.set_title(t);axx.set_aspect('equal')
                if (a==0 and sign<0) or (a==1 and sign>0):aa.invert_xaxis()
            if z is not None:ax.autoscale();ax.set_aspect('equal');ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)')
            fig.suptitle(title+(' | cut Z = %.3f m'%z if z is not None else ' | local coordinates (m)'));pdf.savefig(fig);plt.close(fig)
