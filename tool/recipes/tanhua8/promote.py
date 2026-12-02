import os
"""Promote an improved wall only if the comparison on calibration holdouts passes."""
import json
from pathlib import Path
import numpy as np
def read(p):
 q=np.load(p/'semantic.npz');return q['v'],q['f'],json.loads((p/'parts.json').read_text())
old=read(Path('baseline'));new=read(Path('.'));met=json.loads(Path('results.json').read_text());accepted={};reverted=[]
for k,(before,after) in met.items():
 if '-' in k:continue
 if after[1]>before[1]+max(5,.08*before[1]) or after[0]>before[0]+5:
  reverted.append(k)
 else:accepted[k]={'median':after[0],'p90':after[1]}
# Preserve per-wall assemblies. Replacing only a host while retaining incompatible frame geometry creates misalignment.
vs=[];fs=[];regs=[];nv=nt=0
for st,n,name,kind in new[2]:
 matches=[k for k in reverted if name==k or name.startswith(k+'-')]
 mo=new
 if matches:
  source=next((it for it in old[2] if it[2]==name),None)
  if source is None:continue
  st,n,_,_=source;mo=old
 tri=mo[1][st:st+n];vid,ii=np.unique(tri,return_inverse=True);verts=mo[0][vid];vs.append(verts);fs.append(ii.reshape(-1,3)+nv);regs.append([nt,len(tri),name,kind]);nv+=len(verts);nt+=len(tri)
np.savez_compressed('semantic.npz',v=np.concatenate(vs),f=np.concatenate(fs).astype('i4'));Path('parts.json').write_text(json.dumps(regs))
Path('promotion.json').write_text(json.dumps({'accepted':accepted,'keptPrior':reverted,'reason':'Held-out P90 worsened by more than max(5 mm, 8%) or median worsened by more than 5 mm.','candidate':met},indent=2))
print('kept prior',reverted)
