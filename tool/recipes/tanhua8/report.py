import os
from plates import cuts
import render,plates
from render import *
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager,rcParams
from scipy.ndimage import distance_transform_edt
from PIL import Image
from assess import model
old=model('baseline');new=model('.');results=json.loads(Path('results.json').read_text())
def setup(m):
 v,f,r=m;sc=od.t.geometry.RaycastingScene();sc.add_triangles(od.core.Tensor(v),od.core.Tensor(f.astype('u4')));render.scene=sc;render.reg=r;plates.reg=r;plates.v=v;plates.f=f
def page(title,sub):
 fig=plt.figure(figsize=(15.8,10.5));fig.text(.045,.94,title,fontsize=24,color='#173c3d');fig.text(.046,.90,sub,fontsize=11,color='#536c66');return fig
def trip(fig,idx):
 return [fig.add_subplot(2,3,idx*3+i+1) for i in range(3)]
def save(fig,pdf,name):
 pdf.savefig(fig,dpi=185);fig.savefig(out/'图纸预览'/(name+'.png'),dpi=120);plt.close(fig)
def projections(fig,axes,config,select=None):
 title=['上一版','本轮复核版','实测点云'];name,U,V,L,O,lim=config;U,V,L,O=map(np.array,[U,V,L,O])
 for ax,mo,text in zip(axes[:2],[old,new],title):
  if select:
   ve,fa,rg=mo;sub=[];rr=[];begin=0
   for st,n,nm,kind in rg:
    if select(nm,kind):sub.append(fa[st:st+n]);rr.append([begin,n,nm,kind]);begin+=n
   mo=(ve,np.concatenate(sub),rr)
  setup(mo);xs,ys,idx,rgb,dep=render.raysheet(U,V,L,O,lim,.020)
  valid=np.isfinite(dep);bg=np.where(valid,dep,60)
  for axis in [0,1]:
   jump=np.abs(np.diff(bg,axis=axis,append=np.take(bg,[-1],axis=axis)))>.095
   rgb[jump]=(rgb[jump]*.55).astype('u1')
  ax.imshow(rgb,origin='lower',extent=lim)
 # Project LAS colors with the same camera axes, crop and front-to-back depth order.
 from rgb import p,color
 pp=p
 if select and name=='portal':mask=(p[:,1]<-4.4)&(p[:,1]>-5.95);pp=p[mask];cp=color[mask]
 else:cp=color
 u=np.sum((pp-O)*U,axis=1);v=np.sum((pp-O)*V,axis=1);dist=np.sum((pp-O)*L,axis=1)
 dx=max(.018,(lim[1]-lim[0])/750);width=int((lim[1]-lim[0])/dx)+1;height=int((lim[3]-lim[2])/dx)+1;i=np.floor((u-lim[0])/dx).astype(int);j=np.floor((v-lim[2])/dx).astype(int)
 keep=(i>=0)&(i<width)&(j>=0)&(j<height);i=i[keep];j=j[keep];order=np.argsort(-dist[keep]);ids=j*width+i
 im=np.full((height*width,3),255,dtype='u1');im[ids[order]]=cp[keep][order];im=im.reshape(height,width,3);d,nn=distance_transform_edt(im.min(2)==255,return_indices=True);im=np.where((d<1.6)[...,None],im[tuple(nn)],im)
 axes[2].imshow(im,origin='lower',extent=lim)
 for ax,txt in zip(axes,title):ax.set_title(txt,loc='left',fontsize=13);ax.set_xlim(*lim[:2]);ax.set_ylim(*lim[2:]);ax.set_aspect('equal');ax.axis('off')
 setup(new)
def slice_rows(fig,z,extent,host,rows):
 palette=['#927660','#963e28','#14676c'];x0,x1,y0,y1=extent;b=a[(abs(a[:,2]-z)<.027)&(a[:,0]>x0)&(a[:,0]<x1)&(a[:,1]>y0)&(a[:,1]<y1)]
 for row,(tag,mo) in enumerate(zip(['上一版','本轮复核版','点云薄片'],[old,new,None])):
  ax=fig.add_axes([.072,rows[row],.86,.186]);ax.set_xlim(x0,x1);ax.set_ylim(y0,y1)
  if mo is not None:
   ax.scatter(b[::3,0],b[::3,1],s=.25,c='#96bdb9',alpha=.58,rasterized=True);setup(mo)
   for nm,k,ls in cuts(z):ax.add_collection(LineCollection(ls,linewidths=.9,colors=palette[row]))
  else:ax.scatter(b[:,0],b[:,1],s=.44,c=palette[row],lw=0,rasterized=True)
  ax.set_aspect('equal',adjustable='box');ax.grid(lw=.35,alpha=.25);ax.set_ylabel('Y / m');ax.set_title(tag,loc='left',fontsize=11,color=palette[row]);ax.tick_params(labelsize=8)
 setup(new)
with PdfPages(out/'重点修正_旧版新版与点云.pdf') as pdf:
 fig=page('整栋形体和入口侧','同一正交相机、同一坐标与裁剪范围。上排看屋脊、入口及相邻墙体，下排看入口侧门窗。')
 projections(fig,trip(fig,0),configs[4]);projections(fig,trip(fig,1),configs[0]);fig.subplots_adjust(left=.035,right=.97,bottom=.06,top=.84,wspace=.10,hspace=.18);save(fig,pdf,'01_整栋与入口侧')
 fig=page('N 墙二层水平切片','对应原截图所在墙段。Z = 5.12 m，点云切片厚 54 mm。三行使用相同尺度；上两行淡青色为实测点。')
 slice_rows(fig,5.12,[-7.16,8.53,6.40,7.96],'N',[.635,.385,.135]);fig.text(.072,.055,'连续墙面按柱跨拟合；柱侧半圆与门窗侧壁单独建模。背面缺点的部位沿用同一柱跨厚度。',size=11);save(fig,pdf,'02_N墙同位切片')
 fig=page('入口侧门窗与拱门返边','上排为 S-01 门洞局部正投影，下排为同一洞口的水平剖切；深处拱券与靠外的矩形凹入依次可辨。')
 cfg=('portal',[1,0,0],[0,0,1],[0,1,0],[0,-22,0],[-1.8,1.8,-.20,3.8]);projections(fig,trip(fig,0),cfg,lambda n,k:n=='S' or n.startswith('S-01'))
 b=a[(abs(a[:,2]-1.45)<.027)&(a[:,1]>-5.95)&(a[:,1]<-4.45)&(abs(a[:,0])<1.8)]
 for ax,mo,txt in zip(trip(fig,1),[old,new,None],['上一版 · Z = 1.45 m','本轮复核版 · Z = 1.45 m','点云 · Z = 1.45 m']):
  if mo:
   setup(mo)
   for n,k,ls in cuts(1.45):
    if n=='S' or n.startswith('S-01'):ax.add_collection(LineCollection(ls,colors='#a3482c',linewidths=1))
  ax.scatter(b[:,0],b[:,1],s=.32,c='#377675',alpha=.55,rasterized=True);ax.set_xlim(-1.8,1.8);ax.set_ylim(-5.92,-4.44);ax.set_aspect('equal');ax.grid(alpha=.25);ax.set_title(txt,loc='left',fontsize=11)
 fig.subplots_adjust(left=.05,right=.97,bottom=.075,top=.84,wspace=.16,hspace=.19);save(fig,pdf,'03_拱门与返边')
 fig=page('复核记录','P90 为 90% 核查点到指定构件表面的距离，单位 mm。门窗按洞口搜索范围核查，整墙含贴墙柱、梁与洞口构件。')
 ax=fig.add_axes([.08,.25,.48,.54]);ids=['N','S','N-01','N-02','N-03','S-01','S-02','S-03','S-04','S-05','S-06','S-07','S-08'];y=np.arange(len(ids));ax.barh(y+.18,[results[i][0][1] for i in ids],height=.33,color='#b4a28e',label='上一版');ax.barh(y-.18,[results[i][1][1] for i in ids],height=.33,color='#267879',label='本轮复核版');ax.set_yticks(y,ids);ax.invert_yaxis();ax.legend();ax.set_xlabel('P90 / mm');ax.grid(axis='x',alpha=.2)
 for k,line in enumerate(['楼层基准','一层代表标高 −0.09 m；二层 +3.62 m。','参考标高取地面、楼板跨多个房间的点带。','屋顶切片随坡面变化，未计作第三层。','','构件关系','洞口隶属墙；窗组件填入洞口。','贴墙柱、梁与墙记录几何邻接。','层间楼梯连接一层与二层。','','仍需现场核实','墙背缺失处的厚度、窗扇材料和构造层。','几何邻接不作为承重判断。']):
  fig.text(.61,.78-k*.044,line,size=13 if k in (0,5,10) else 10,color='#204c49')
 fig.text(.07,.12,'复核使用 LAZ 各数据块中未参与建模的另一组点。图中为本楼内部复核结果，现场尚无独立尺量控制。',size=11);save(fig,pdf,'04_复核记录')
setup(new)
