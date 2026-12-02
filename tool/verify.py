"""Check exported geometry, hierarchy and held-out measurements again after writing."""
import json
import struct
import sys
from pathlib import Path
import numpy as np

def verify(root):
    path=next(root.glob('*.glb'))
    raw=path.read_bytes()
    magic,version,size,js,kind=struct.unpack_from('<4sIII4s',raw)
    if (magic,version,size,kind)!=(b'glTF',2,len(raw),b'JSON'):raise ValueError('GLB 文件头无效')
    doc=json.loads(raw[20:20+js]);offset=28+js
    def array(i,dtype,width):
        acc=doc['accessors'][i];view=doc['bufferViews'][acc['bufferView']];n=acc['count']
        if view['byteLength']<n*width*4:raise ValueError('构件缓冲区长度不足')
        return np.frombuffer(raw,dtype,count=n*width,offset=offset+view['byteOffset']).reshape(n,width)
    nodes=doc['nodes'];seen=set()
    def inspect(i):
        if i in seen:raise ValueError('构件存在重复宿主或循环')
        seen.add(i)
        for child in nodes[i].get('children',[]):inspect(child)
    for i in doc['scenes'][0]['nodes']:inspect(i)
    if len(seen)!=len(nodes):raise ValueError('存在未挂接构件')
    for mesh in doc['meshes']:
        for prim in mesh['primitives']:
            xyz=array(prim['attributes']['POSITION'],'<f4',3);idx=array(prim['indices'],'<u4',1)
            if not np.isfinite(xyz).all() or idx.size%3 or idx.max()>=len(xyz):raise ValueError('网格坐标或三角形索引无效')
    audit=json.loads((root/'复核记录.json').read_text());flags=[]
    if 'stats' in audit:
        for name,rec in audit['stats'].items():
            old,new=rec['before'],rec['after']
            if new[1]>old[1]+max(5,.08*old[1]) or new[0]>old[0]+5:flags.append(name+' 留出点偏差增大')
        for name,rate in audit['clearCoreFraction'].items():
            if rate<1:flags.append(name+' 洞口中心有遮挡')
    else:
        for w in audit['walls']:
            if w['blindBaseline_m'] is None:flags.append(w['wall']+' 核查样本不足')
            if w['exported']!='straight' and w['rollback']:flags.append(w['wall']+' 回退状态异常')
        if audit.get('vision') and 'error' in audit['vision']:flags.append('视觉服务未完成复核')
    if (root/'视觉复核.json').exists() and 'error' in json.loads((root/'视觉复核.json').read_text()):flags.append('视觉服务未完成复核')
    result=dict(geometry='通过',meshes=len(doc['meshes']),nodes=len(seen),numericFlags=flags,status='有待复核项' if flags else '已通过本次自动检查')
    (root/'交付检查.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));return result
if __name__=='__main__':print(json.dumps(verify(Path(sys.argv[1])),ensure_ascii=False))
