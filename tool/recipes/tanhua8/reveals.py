import os
from faces import *
from core import a
openings=json.loads(Path('old-open.json').read_text());result={}
for op in openings:
 n=op['host'];typ=op['type']
 if n not in ('N','S') or typ=='arch':continue
 l,r,bot,head=[op[k] for k in ['lo','hi','sill','head']]
 sel=(a[:,0]>l-.25)&(a[:,0]<r+.25)&(a[:,2]>bot-.22)&(a[:,2]<head+.22)&(abs(a[:,1]-(7.5 if n=='N' else -5.5))<.85)
 x,y,z=a[sel].T;pr,t=face(n,x,z);f=(y-pr)/t
 def edge(p,init,mask,window):
  q=p[mask&(abs(p-init)<window)];hist,e=np.histogram(q,bins=np.arange(init-window,init+window+.005,.008));j=np.argmax(np.convolve(hist,[1,2,1],'same'));sub=q[abs(q-(e[j]+.004))<.016]
  return (round(float(np.median(sub)),3),len(sub)) if len(sub)>=8 else (init,0)
 measurements=[]
 for frac in [.19,.81]:
  band=abs(f-frac)<.15;vertical=(z>bot+.14)&(z<head-.14);horizontal=(x>l+.12)&(x<r-.12)
  measurements.append([edge(x,l,band&vertical,.18),edge(x,r,band&vertical,.18),edge(z,bot,band&horizontal,.20),edge(z,head,band&horizontal,.20)])
 vals=np.array([[p[0] for p in row] for row in measurements]);counts=np.array([[p[1] for p in row] for row in measurements])
 for i in range(4):
  if counts[0,i]==0 and counts[1,i]>0:vals[0,i]=vals[1,i]
  if counts[1,i]==0 and counts[0,i]>0:vals[1,i]=vals[0,i]
 slope=np.clip((vals[1]-vals[0])/.62,-.12,.12);near=vals[0]-.19*slope;far=vals[1]+.19*slope
 result[op['id']]=dict(faces=np.round([near,far],3).tolist(),support=counts.tolist())
 print(op['id'],np.round(near,2),np.round(far,2),counts.tolist())
Path('reveals.json').write_text(json.dumps(result))
