import os
from core import *
import laspy,matplotlib.pyplot as plt
from scipy.spatial import cKDTree
g=laspy.read(os.environ['SURVEY_RGB']);p=np.column_stack([g.x,g.y,g.z]);color=np.clip((np.column_stack([g.red,g.green,g.blue])/65535)**.6*255,0,255).astype('u1')
def proj(h,sgn,res=.03):
 k=1-h;u=sgn*p[:,h];z=p[:,2];depth=p[:,k]*(sgn if h else -sgn)
 # view sign S positive x, N negative x, E positive y, W negative y; nearest S=-y, E=+x
 lim=(np.floor(u.min())-.25,np.ceil(u.max())+.25,-.8,10.55);nx=int(np.ceil((lim[1]-lim[0])/res));nz=int(np.ceil((lim[3]-lim[2])/res));ix=((u-lim[0])/res).astype(int);iz=((z-lim[2])/res).astype(int);idx=(iz*nx+ix)
 order=np.argsort(depth);im=np.ones((nz*nx,3),dtype='u1')*250;im[idx[order]]=color[order];im=im.reshape(nz,nx,3)
 return im,lim
if __name__=='__main__':
 fig,axs=plt.subplots(2,2,figsize=(18,10))
 for ax,(h,sgn) in zip(axs.flat,[(0,1),(0,-1),(1,-1),(1,1)]):
  im,l=proj(h,sgn,.045);ax.imshow(im,extent=l,origin='lower');ax.grid(alpha=.23);ax.set_xticks(np.arange(np.ceil(l[0]),l[1]));ax.set_yticks(range(11))
 fig.tight_layout();fig.savefig('color.jpg',dpi=110)
