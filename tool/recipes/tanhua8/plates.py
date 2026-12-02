import os
from render import *
from shapely.geometry import MultiLineString
from shapely.ops import polygonize,unary_union
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager,rcParams
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
from scipy.ndimage import median_filter
font=font_manager.FontProperties(fname='/System/Library/Fonts/Supplemental/Arial Unicode.ttf')
font_manager.fontManager.addfont(font.get_file());rcParams.update({'font.family':font.get_name(),'pdf.fonttype':42,'axes.unicode_minus':False,'font.size':8,'figure.facecolor':'white'})
red='#a74d31';ink='#253e40';gray='#657875';teal='#2b696d'
preview=out/'图纸预览';preview.mkdir(exist_ok=True)
def texts(fig,x,y,s,size=10,color=ink):fig.text(x/420,y/297,s,fontsize=size,color=color,va='center')
def page(title,code,subtitle):
 fig=plt.figure(figsize=(420/25.4,297/25.4));texts(fig,12,282,title,23);texts(fig,12,269,subtitle,10,gray);texts(fig,350,282,'探花巷 8 号  /  '+code,11)
 fig.add_artist(Line2D([.028,.972],[.875,.875],lw=.8,c=ink,transform=fig.transFigure));return fig
def pane(fig,xmid,cy,lim):
 x0,x1,y0,y1=lim;w=(x1-x0)*8;h=(y1-y0)*8
 ax=fig.add_axes([(xmid-w/2)/420,(cy-h/2)/297,w/420,h/297]);ax.set_xlim(x0,x1);ax.set_ylim(y0,y1);ax.set_aspect('equal');ax.axis('off');return ax
def footer(fig,desc,extra):
 texts(fig,12,45,desc,10);texts(fig,12,35,extra,9,gray)
 fig.add_artist(Line2D([.028,.972],[.086,.086],lw=.6,c=gray,transform=fig.transFigure))
 texts(fig,12,15,'现状修缮底图  ·  初版复核     |     米     |     A3 原尺寸打印 1:125',9)
 ax=fig.add_axes([.78,.031,40/420,.05]);ax.set_xlim(0,5);ax.set_ylim(0,1);ax.axis('off')
 for i in range(5):ax.add_patch(Rectangle((i,.27),1,.16,color=ink if i%2==0 else '#b4c0bf'))
 for x,txt in [(0,'0'),(2,'2'),(5,'5 m')]:ax.text(x,.53,txt,ha='center',size=7)
def save(fig,title,pdf):
 pdf.savefig(fig,dpi=185);fig.savefig(preview/(title+'.png'),dpi=116);plt.close(fig)
def dim(ax,lo,hi,pos,label,horiz=True):
 if horiz:
  ax.plot([lo,hi],[pos,pos],lw=.55,c=gray);ax.vlines([lo,hi],pos-.12,pos+.12,lw=.6,color=gray);ax.text((lo+hi)/2,pos+.12,label,ha='center',size=7,color=ink)
 else:
  ax.plot([pos,pos],[lo,hi],lw=.55,c=gray);ax.hlines([lo,hi],pos-.12,pos+.12,lw=.6,color=gray);ax.text(pos-.08,(lo+hi)/2,label,rotation=90,va='center',ha='right',size=7,color=ink)
def cuts(z):
 result=[]
 for st,n,name,kind in reg:
  if kind in ('roof','floor'):continue
  tri=v[f[st:st+n]];ds=tri[:,:,2]-z;cross=(ds.min(1)<0)&(ds.max(1)>=0);tri=tri[cross];ds=ds[cross];line=np.zeros((len(tri),2,2));cnt=np.zeros(len(tri),int)
  for i,j in [(0,1),(1,2),(2,0)]:
   take=(ds[:,i]<0)!=(ds[:,j]<0);q=ds[take,i]/(ds[take,i]-ds[take,j]);line[take,cnt[take]]=tri[take,i,:2]+q[:,None]*(tri[take,j,:2]-tri[take,i,:2]);cnt[take]+=1
  line=np.round(line,5);line=line[np.linalg.norm(line[:,0]-line[:,1],axis=1)>.00001]
  if len(line):result.append((name,kind,line))
 return result
def plot_plan(pdf,num,z):
 title=f'{num}层平面图';fig=page(title,'P0'+str(num),f'水平剖切 Z = {z:.2f} m     ·     右图点云截取相同标高上下各 30 mm，坐标沿用扫描 X、Y 轴。')
 texts(fig,12,251,'构件剖切与主要洞口',13);texts(fig,217,251,'点云薄片与模型截线叠合',13)
 lim=[-8.9,13.9,-7.65,11.3];ax,ar=[pane(fig,x,153,lim) for x in (105,314)]
 sections=cuts(z);bbox=[]
 for name,kind,lines in sections:
  if kind=='wall':bbox.append(lines.reshape(-1,2))
  ax.add_collection(LineCollection(lines,color=ink,linewidths=.52));ar.add_collection(LineCollection(lines,color=red,linewidths=.34,alpha=.86,zorder=4))
  for p in polygonize(MultiLineString(list(lines))):
   q=np.array(p.exterior.coords);ax.fill(q[:,0],q[:,1],color='#bcc9c4',lw=0,zorder=0)
 if num==2:
  from shapely.geometry import Polygon
  polys=[]
  for st,n,nm,knd in reg:
   if nm!='R02':continue
   ts=v[f[st:st+n]];ts=ts[np.max(ts[:,:,2],axis=1)<z]
   for tr in ts:
    p=Polygon(tr[:,:2])
    if p.area>.0001:polys.append(p)
  if polys:
   ext=unary_union(polys);geoms=[ext] if ext.geom_type=='Polygon' else list(ext.geoms)
   for poly in geoms:
    line=np.array(poly.exterior.coords);ax.plot(line[:,0],line[:,1],lw=.48,ls='--',color=gray)
   ax.text(10.45,8.08,'下方屋面',size=6,color=gray)
 # Include the visible stair run under the cutting plane.
 for st,n,na,kind in reg:
  if kind!='stair':continue
  vv=v[f[st:st+n]].reshape(-1,3)
  if vv[:,2].max()>z+.04:continue
  l,b=vv[:,:2].min(0);r,t=vv[:,:2].max(0);ax.add_patch(Rectangle((l,b),r-l,t-b,fill=False,linewidth=.38,edgecolor='#718980'))
 b=a[abs(a[:,2]-z)<.03];ar.scatter(b[:,0],b[:,1],s=.20,c='#246b73',alpha=.70,lw=0,rasterized=True)
 pts=np.concatenate(bbox);x0,y0=pts.min(0);x1,y1=pts.max(0);dim(ax,x0,x1,-6.69,f'墙体投影总宽  {x1-x0:.2f} m');dim(ax,y0,y1,-7.79,f'{y1-y0:.2f} m',False)
 for lab,(x,y) in {'W':(-6.42,3.7),'S':(-3.6,-5.95),'N':(-3.7,7.7),'E':(8.77,-1.1),'AN':(11,9.54),'I01':(-4,-2.22),'I04':(5,2.55),'I09':(.07,3.47)}.items():ax.text(x,y,lab,size=6.5,color=teal,ha='center')
 ax.annotate('+Y',xy=(11.3,-1.4),xytext=(11.3,-3.4),ha='center',arrowprops=dict(arrowstyle='->',color=teal),size=8,color=teal)
 footer(fig,'青灰填充为剖到的构件。右图青色为点云，细红线为同高模型边界，局部重影可用于定位待调墙段。','W 墙保留随平面位置及高度变化的轮廓。缺少双面数据的墙厚采用显示厚度，不能作为拆改净尺寸。')
 save(fig,title,pdf)
def elevation(pdf,i):
 name,U,V,L,O,base=configs[i];s={'S':'负 Y','N':'正 Y','W':'负 X','E':'正 X'}[name];title=f'{s} 侧立面图';fig=page(title,'E0'+str(i+1),f'从扫描坐标{s}侧面向建筑     ·     视图为平行正投影，四向均使用同一标高基准。')
 texts(fig,12,251,'构件立面与洞口定位',13);texts(fig,217,251,'实测彩色点云与轮廓叠合',13)
 lim=[base[0]-.65,base[1]+.65,-1.65,11];ax,ar=[pane(fig,x,163,lim) for x in (105,314)]
 X,Y,ids,clr,dep=raysheet(U,V,L,O,base,.018);present=ids<len(reg)
 # Trace actual visible junctions and depth jumps across a single component.
 diff=np.zeros_like(ids,bool);dt=np.where(np.isfinite(dep),dep,100)
 for axis in [0,1]:
  ch=np.diff(dt,axis=axis,append=np.take(dt,[-1],axis=axis));di=np.diff(ids,axis=axis,append=np.take(ids,[-1],axis=axis));diff|=(abs(ch)>.16)|(di!=0)
 grayim=np.full((*ids.shape,3),255,dtype='uint8');grayim[present]=(226+.10*clr[present]).astype('u1');grayim[diff]=[61,75,72]
 ax.imshow(grayim,extent=base,origin='lower',interpolation='antialiased');h,sg={'S':(0,1),'N':(0,-1),'W':(1,-1),'E':(1,1)}[name];im,ext=proj(h,sg,.047)
 # Consolidate one-pixel sampling gaps without drawing across larger unobserved regions.
 valid=im.min(2)<249;ds,nn=nd.distance_transform_edt(~valid,return_indices=True);im=np.where(((~valid)&(ds<1.6))[...,None],im[tuple(nn)],im)
 ar.imshow(im,extent=ext,origin='lower',alpha=.81);overlay=np.empty((*diff.shape,4));overlay[:,:,:3]=[.72,.19,.07];overlay[:,:,3]=np.where(diff,.79,0)
 ar.imshow(overlay,extent=base,origin='lower',interpolation='nearest')
 relevant=[o for o in op if o['host'] in ([name]+({'N':['AN'],'E':['AE']}.get(name,[])))]
 for j,o in enumerate(relevant):
  x=sg*(o['lo']+o['hi'])/2;ht=o['head'];ax.annotate(o['id'],(x,ht),xytext=(x+(.23 if j%2==0 else -.23),ht+.42),ha='center',size=6,color=teal,arrowprops=dict(arrowstyle='-',lw=.35,color=teal),bbox=dict(facecolor='white',alpha=.78,edgecolor='none',pad=.15))
 # True orthographic overall projected span.
 pts=np.sum(v*np.array(U),axis=1);dim(ax,pts.min(),pts.max(),-.94,f'构件投影总宽  {np.ptp(pts):.2f} m')
 for z0 in [0,3.6,7.2]:
  ax.plot([base[0],base[0]+.38],[z0,z0],color=gray,lw=.45);ax.text(base[0]+.04,z0+.08,f'{z0:.2f}',size=6.2,color=gray)
 labels={'S':'S-01 为拱形入口。S-02 可见格栅，其余窗位依洞缘、色差及凹入深度识别。','N':'上部三处窗洞分别编号。右图还保留附屋低位开口及扫描遮挡。','W':'侧墙下部局部退进，属于墙线变化。保留转折位置，未将整块扫描空区判成窗。','E':'上部两处为窗洞；低位通道与附屋相接。附屋东面另有一处窗位。'}
 footer(fig,labels[name],'红线为模型可见边界和深度转折。窗口后方可能看到室内构件；窗扇材质、开启方式与墙体背面仍需现场核查。')
 save(fig,title,pdf)
def schedule(pdf):
 fig=page('洞口索引与量尺','A01','构件编号与模型一致。宽度沿扫描平面中的墙长主方向量取，标高沿扫描 Z 轴，单位均为米。')
 labels={'arch':'拱形入口','door':'门形通口','window':'窗洞','sash':'窗位／边框示意','lattice':'格窗／格栅示意','opening':'开口'}
 for col,items in enumerate([op[:19],op[19:]]):
  x=12+col*208
  for of,tx in [(0,'编号'),(30,'判读'),(87,'宽'),(108,'底标高'),(138,'顶标高'),(168,'净高¹')]:texts(fig,x+of,248,tx,9,teal)
  for j,o in enumerate(items):
   y=236-j*9.6
   for of,val in [(0,o['id']),(30,labels[o['type']]),(87,o['hi']-o['lo']),(108,o['sill']),(138,o['head']),(168,o['head']-o['sill'])]:texts(fig,x+of,y,val if isinstance(val,str) else f'{val:.2f}',8)
 texts(fig,12,47,'¹ 拱形入口净高取拱顶。窗洞表示洞缘可辨、窗扇未定；门形通口不代表已识别门扇。',10)
 texts(fig,12,35,'尺寸用于本版对照。源点云单位为米，尚无现场独立尺量基准。格栅只作形态示意，单侧可见墙面的背面厚度须复测。',9,gray)
 save(fig,'洞口索引',pdf)

def checkpage(pdf):
 from scipy.stats import binned_statistic_2d
 from matplotlib.colors import BoundaryNorm,ListedColormap
 fig=page('墙面偏差复核','Q01','另从原始 LAZ 抽取建模抽样之外的点。各格显示该格点到对应墙构件表面的距离 P90，样本少于 12 点留白。')
 cmap=ListedColormap(['#d6e7df','#9fc6c1','#e0b470','#b56a4f','#913e32']);norm=BoundaryNorm([0,20,50,100,200,10000],5)
 for j,key in enumerate(['S','N','W','E']):
  q=np.load('chk_'+key+'.npz');xx=np.arange(np.floor(q['u'].min()/.45)*.45,q['u'].max()+.46,.45);zz=np.arange(.4,6.71,.4)
  pts=q['e']*1000;h=binned_statistic_2d(q['z'],q['u'],pts,lambda d:np.percentile(d,90) if len(d)>=12 else np.nan,bins=[zz,xx]).statistic
  x=20+(j%2)*207;y=158-(j//2)*92
  ax=fig.add_axes([x/420,y/297,175/420,66/297]);ax.pcolormesh(xx,zz,h,cmap=cmap,norm=norm);ax.set_ylabel('Z  /  m',size=8);ax.set_xlabel(('扫描 X' if key in ['S','N'] else '扫描 Y')+'  /  m',size=8,labelpad=1);ax.tick_params(labelsize=7);ax.set_title(f"{key} 墙"+('样段' if key=='W' else '')+f"    中位 {np.median(pts):.0f} mm   ·   P90 {np.percentile(pts,90):.0f} mm",size=10,loc='left',color=ink)
 texts(fig,15,47,'P90 距离（毫米）',9)
 for j,text in enumerate(['0–20','20–50','50–100','100–200','≥200']):
  x=56+j*39;fig.add_artist(Rectangle((x/420,45/297),6/420,4/297,transform=fig.transFigure,color=cmap.colors[j]));texts(fig,x+8,47,text,8)
 texts(fig,15,32,'W 墙取 Y = 2.40 至 6.75 m 样段。S、N 墙含归属该墙的梁、柱及门窗，距离为点至相应构件集合的最近距离。',10)
 texts(fig,15,20,'S、N、E 取引导墙线两侧各 0.26 m 搜索带；W 只核墙样段。暖色区优先复核洞口返边、附墙构件及墙厚。分档仅供定位，未约定验收限差。',8,gray)
 save(fig,'墙面偏差复核',pdf)

if __name__=='__main__':
 with PdfPages(out/'探花巷8号_平面与四向立面对照.pdf') as pdf:
  for i,z in enumerate([1.45,5.12],1):plot_plan(pdf,i,z)
  for i in range(4):elevation(pdf,i)
  schedule(pdf)
  checkpage(pdf)
