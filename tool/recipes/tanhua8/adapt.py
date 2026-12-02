import os
from pathlib import Path
from faces import *
from core import a
p=Path('reveals.json');vals=json.loads(p.read_text())
for id,ext in [('S-02',[-3.50,-2.46,1.17,2.72]),('S-03',[3.80,4.52,1.83,2.60]),('S-04',[5.65,6.39,1.81,2.60]),('S-06',[-.44,.29,4.59,5.68]),('S-07',[3.79,4.48,4.61,5.57])]:
 v=np.array(vals[id]['faces']);delta=np.clip((v[1]-v[0])*.45,-.025,.025);vals[id]['faces']=np.round([ext,ext+delta],3).tolist()
p.write_text(json.dumps(vals))
