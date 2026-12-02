"""Rebuild the calibrated building from the source survey in an isolated run."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import laspy
import numpy as np
ROOT=Path(__file__).resolve().parent
def run(source, color_file, dest, work):
    shutil.copytree(ROOT/'recipes/tanhua8',work,dirs_exist_ok=True)
    shutil.copy2(ROOT/'assets/three.js',work/'three.js')
    chunks=[]
    with laspy.open(source) as scan:
        for block in scan.chunk_iterator(1_000_000):
            chunks.append(np.column_stack([np.asarray(block[k])[::13] for k in ['X','Y','Z']]).astype('f4')*scan.header.scales.astype('f4')+scan.header.offsets.astype('f4'))
    sample=np.concatenate(chunks);np.save(work/'sample.npy',sample)
    if color_file is None:
        color_file=work/'display.las'
        header=laspy.LasHeader(point_format=2,version='1.2');header.scales=[.001]*3
        las=laspy.LasData(header);las.x,las.y,las.z=sample[::7].T
        las.red=las.green=las.blue=np.full(len(las.points),22000,dtype='u2');las.write(color_file)
        for filename in ['plates.py','report.py']:
            p=work/filename;p.write_text(p.read_text().replace('实测彩色点云','实测点云（统一灰色）'))
    g=laspy.read(color_file)
    pts=np.column_stack([g.x,g.y,g.z]);ids=np.random.default_rng(42).choice(len(pts),min(350000,len(pts)),replace=False)
    np.rint(pts[ids]*1000).astype('<i2').tofile(work/'pv.bin')
    if 'red' in g.point_format.dimension_names:
        c=np.column_stack([g.red[ids],g.green[ids],g.blue[ids]]);c=(c/(256 if c.max()>255 else 1)).astype('u1')
    else:c=np.full((len(ids),3),130,dtype='u1')
    c.tofile(work/'pc.bin')
    env=dict(os.environ,SURVEY_LAS=str(source),SURVEY_RGB=str(color_file),SURVEY_OUTPUT=str(dest),OMP_NUM_THREADS='4')
    scripts=['faces','reveals','adapt','make','assess','promote','assess','mkchecks','export','plates','report','blind']
    with (dest/'运行记录.txt').open('w') as log:
        for s in scripts:
            print('执行',s,flush=True);log.write('\n'+s+'\n');log.flush()
            subprocess.run([sys.executable,str(work/(s+'.py'))],cwd=work,env=env,stdout=log,stderr=log,check=True)
    shutil.copyfile(work/'promotion.json',dest/'逐墙版本筛选.json')
