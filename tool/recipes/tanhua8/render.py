import os
import json
from pathlib import Path
import numpy as np,open3d as od
from scipy import ndimage as nd
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from core import walls,a
from rgb import proj
from skimage.measure import find_contours
out=Path(os.environ['SURVEY_OUTPUT'])
obj=np.load('semantic.npz');v=obj['v'];f=obj['f'];reg=json.loads(Path('parts.json').read_text());op=json.loads(Path('open.json').read_text())
scene=od.t.geometry.RaycastingScene();scene.add_triangles(od.core.Tensor(v),od.core.Tensor(f.astype('u4')))
def ray(U,V,look,origin,X,Y):
 dirs=np.broadcast_to(look,(*X.shape,3));xyz=origin+X[...,None]*U+Y[...,None]*V
 rays=np.concatenate([xyz,dirs],-1).astype('f4');r=scene.cast_rays(od.core.Tensor(rays));return {k:r[k].numpy() for k in ['t_hit','primitive_ids','primitive_normals']}
def raysheet(U,V,look,origin,lim,step=.025):
 xs=np.arange(lim[0],lim[1]+step/2,step);ys=np.arange(lim[2],lim[3]+step/2,step);X,Y=np.meshgrid(xs,ys);r=ray(np.array(U),np.array(V),look,np.array(origin),X,Y)
 valid=np.isfinite(r['t_hit']);idx=np.searchsorted(np.array([i+j for i,j,_,_ in reg]),r['primitive_ids'],side='right');norm=r['primitive_normals'];norm*=np.where(np.sum(norm*np.array(look),axis=-1)>0,-1,1)[...,None]
 col={'panel':[158,152,134],'beam':[157,132,108],'column':[165,139,110],'wall':[210,197,175],'roof':[104,118,122],'floor':[170,156,138],'frame':[106,76,52],'stair':[162,153,131]};colors=np.array([col[g[3]] for g in reg]+[[255]*3]);shade=.87+.12*abs(norm[:,:,2])+.055*norm[:,:,0]-.035*norm[:,:,1]
 rgb=np.clip(colors[idx]*shade[...,None],0,255).astype('u1');rgb[~valid]=255
 return xs,ys,idx,rgb,r['t_hit']
def preview():
 fig,axs=plt.subplots(2,3,figsize=(17,10))
 for ax,config in zip(axs.flat,configs):
  nm,U,V,L,O,lim=config;xs,ys,idx,rgb,depth=raysheet(U,V,L,O,lim);ax.imshow(rgb,origin='lower',extent=lim);ax.set_title(nm)
 fig.tight_layout();fig.savefig('review.jpg')
def iso(az,el):
 view=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)]);U=np.cross([0,0,1],view);U/=np.linalg.norm(U);V=np.cross(view,U)
 return ('ISO',U,V,-view,view*40+[2.5,2,3.9],[-13,13,-9,9])
configs=[('S',[1,0,0],[0,0,1],[0,1,0],[0,-22,0],[-8,13.5,-1,10.7]),('N',[-1,0,0],[0,0,1],[0,-1,0],[0,22,0],[-13.5,8,-1,10.7]),('W',[0,-1,0],[0,0,1],[1,0,0],[-22,0,0],[-10.5,6.5,-1,10.7]),('E',[0,1,0],[0,0,1],[-1,0,0],[22,0,0],[-6.5,10.5,-1,10.7]),iso(-1.95,.53),iso(.82,.56)]
if __name__=='__main__':preview()
