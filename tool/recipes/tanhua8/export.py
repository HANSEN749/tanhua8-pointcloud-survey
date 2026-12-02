import os
import base64,gzip,json,struct
from pathlib import Path
import numpy as np
out=Path(os.environ['SURVEY_OUTPUT']);d=Path('.')
r=json.loads(Path('parts.json').read_text());op=json.loads(Path('open.json').read_text())
m=np.load('semantic.npz');v=m['v'];f=m['f']
colors={'panel':[.58,.55,.46,1],'beam':[.54,.42,.31,1],'column':[.6,.48,.35,1],'wall':[.8,.75,.65,1],'roof':[.28,.33,.35,1],'frame':[.25,.16,.10,1],'floor':[.60,.57,.49,1],'stair':[.53,.48,.4,1]};kinds=list(colors)
doc={'asset':{'version':'2.0','generator':'探花巷8号点云构件重建'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'name':'探花巷8号','rotation':[-.70710678,0,0,.70710678],'children':list(range(1,len(r)+1)),'extras':{'unit':'meter','reference':'LAS local XYZ; Z-up before root transform'}}],'meshes':[],'bufferViews':[],'accessors':[],'materials':[{'name':k,'doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':colors[k],'metallicFactor':0,'roughnessFactor':.92}} for k in kinds]}
buf=bytearray()
def append(a,typ,component,target,mm=False):
 offset=len(buf);buf.extend(a.tobytes());buf.extend(b'\0'*((-len(buf))%4))
 doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':a.nbytes,'target':target})
 acc={'bufferView':len(doc['bufferViews'])-1,'componentType':component,'count':len(a),'type':typ}
 if mm:acc.update(min=a.min(0).tolist(),max=a.max(0).tolist())
 doc['accessors'].append(acc);return len(doc['accessors'])-1
for i,(st,n,name,kind) in enumerate(r):
 tri=f[st:st+n];lo=tri.min();hi=tri.max()+1;pos=append(v[lo:hi].astype('<f4'),'VEC3',5126,34962,True);ix=append((tri-lo).astype('<u4').ravel(),'SCALAR',5125,34963)
 doc['meshes'].append({'name':name,'primitives':[{'attributes':{'POSITION':pos},'indices':ix,'material':kinds.index(kind)}]});doc['nodes'].append({'name':name,'mesh':i,'extras':{'kind':kind,'openings':[i for i in op if i['host']==name]}})
from core import walls as wall_guides
jrevs=json.loads(Path('reveals.json').read_text())
# Hierarchy is separate from render primitives. A frame with six rails still has one fill identity.
nodes=doc['nodes'];nodes[0]['children']=[];relations=[];levelnames=['L01','L02'];datums=[-.09,3.62]
def group(id,label,root,extra):
 ix=len(nodes);nodes.append({'name':label,'children':[],'extras':dict(id=id,**extra)});nodes[root].setdefault('children',[]).append(ix);return ix
levels={lev:group(lev,lab,0,dict(kind='storey',elevation=el)) for lev,lab,el in zip(levelnames,['一层','二层'],datums)}
physical={name:i+1 for i,(_,_,name,_) in enumerate(r)}
def storeys(st,n):
 zz=v[f[st:st+n]].reshape(-1,3)[:,2];return [lev for lev,test in zip(levelnames,[zz.min()<3.58,zz.max()>3.66]) if test] or ['L02']
containers={};voids={};fills={};walls3={}
for st,n,name,kind in r:
 if kind!='wall' or name.startswith('S-01-'):continue
 sv=storeys(st,n);idx=physical[name];levels_for=levels[sv[0]]
 nodes[levels_for]['children'].append(idx);containers[name]=idx;ex=nodes[idx]['extras'];ex.update(id=name,storeys=sv,containedIn=sv[0])
 walls3[name]=dict(storeys=sv,openings=[],adjacentColumns=[],adjacentBeams=[])
for it in op:
 host=it['host'];id=it['id'];sv='L01' if it['sill']<3.58 else 'L02'
 extra={'kind':'opening','hostWall':host,'storey':sv,'category':it['type'],'sill':it['sill'],'head':it['head'],'station':[it['lo'],it['hi']]}
 if id in jrevs:extra['measuredFaceBounds']=jrevs[id]
 ix=group(id,id+' 洞口',containers[host],extra);voids[id]=ix;walls3[host]['openings'].append(id);relations.append([id,'voids',host])
flight=group('STAIR-01','连接一层与二层的梯段',levels['L01'],{'kind':'stairFlight','connectsStoreys':levelnames})
for st,n,name,kind in r:
 if name in containers:continue
 sv=storeys(st,n);idx=physical[name];ex=nodes[idx]['extras'];ex.update(id=name,storeys=sv)
 o=next((k for k in voids if name.startswith(k+'-')),None)
 if o and kind in ('frame','panel'):
  if o not in fills:
   fills[o]=group(o+'-FILL',o+' 窗构件',voids[o],{'kind':'windowAssembly','fillsOpening':o,'hostWall':o.split('-')[0],'storeys':sv});relations.append([o+'-FILL','fills',o])
  dest=fills[o];ex.update(fillsOpening=o,hostWall=o.split('-')[0])
 elif o:
  dest=voids[o];ex.update(boundsOpening=o,hostWall=o.split('-')[0])
 elif kind=='stair':dest=flight;ex.update(partOf='STAIR-01')
 else:dest=levels[sv[0]]
 nodes[dest].setdefault('children',[]).append(idx)
 if kind in ['column','beam']:
  if name.startswith(('N-','S-')):targets=[name[0]]
  else:
   # Interval and distance test against the wall guides; a recorded contact is geometric, never a load claim.
   pts=v[f[st:st+n]].reshape(-1,3);x,y,z=np.median(pts,axis=0);targets=[]
   for w in wall_guides:
    host,k,low,high,v0,v1,t=w;u=[x,y][k];coord=[x,y][1-k];base=np.interp(u,[low,high],[v0,v1])
    if low-.12<=u<=high+.12 and abs(coord-base)<.20 and host in walls3:targets.append(host)
  ex['adjacentWalls']=targets
  for host in targets:
   walls3[host]['adjacentColumns' if kind=='column' else 'adjacentBeams'].append(name);relations.append([name,'geometricallyAdjacentTo',host])
nodes[0]['extras'].update(storeyDatums=dict(zip(levelnames,datums)),relationSemantics='survey geometry; structural support not assessed')
# Validate reachability, unique ownership and all opening/fill references before writing a GLB.
seen=set()
def visit(i):
 if i in seen:raise ValueError('Multiple owners or cycle')
 seen.add(i)
 for child in nodes[i].get('children',[]):visit(child)
visit(0)
assert len(seen)==len(nodes) and sum(len(w['openings']) for w in walls3.values())==len(op)
assert all(q['host'] in walls3 for q in op)
(out/'构件关系.json').write_text(json.dumps({'units':'m','storeys':dict(zip(levelnames,datums)),'walls':walls3,'relations':relations,'scanFaceEvidence':jrevs,'bayFit':json.loads(Path('params.json').read_text())},ensure_ascii=False,indent=2))

doc['buffers']=[{'byteLength':len(buf)}];j=json.dumps(doc,ensure_ascii=False,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
glb=b'glTF'+struct.pack('<II',2,28+len(j)+len(buf))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf
(out/'探花巷8号_构件模型.glb').write_bytes(glb)
def enc(b):return base64.b64encode(gzip.compress(b,compresslevel=4)).decode()
html=Path('viewer.html').read_text().replace('THREE_SOURCE', (d/'three.js').read_text()).replace('MODEL_BIN',enc(glb)).replace('POINT_BIN',enc((d/'pv.bin').read_bytes())).replace('COLOR_BIN',enc((d/'pc.bin').read_bytes()))
(out/'查看构件模型.html').write_text(html)
