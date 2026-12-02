import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from datetime import datetime
CASE_HASH='b4a044c3844170a8edc9b608c162806e95d84af0502864e9d13200a40f1cd1da'
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description='点云建筑重建与回查')
    p.add_argument('input',nargs='?',type=Path);p.add_argument('--output',type=Path,default=Path('建模结果'))
    p.add_argument('--mode',choices=['auto','survey','discover'],default='auto')
    p.add_argument('--color-cloud',type=Path);p.add_argument('--vision-config',type=Path);p.add_argument('--list-models',action='store_true')
    p.add_argument('--unit-scale',type=float,default=1.,help='新项目每个坐标单位对应的米数');a=p.parse_args()
    cfg=json.loads(a.vision_config.read_text()) if a.vision_config else None
    if a.list_models:
        if not cfg:p.error('列模型需要 --vision-config')
        from vision import models
        for model in models(cfg):print(model)
        return
    if not a.input or not a.input.is_file() or a.input.suffix.lower() not in ('.las','.laz'):p.error('请输入存在的 LAS 或 LAZ 文件')
    if not 0<a.unit_scale<1e6:p.error('单位倍率无效')
    source=a.input.resolve()
    baseline = Path(__file__).resolve().parent / 'recipes/tanhua8/baseline/semantic.npz'
    if a.mode == 'survey' and not baseline.is_file():
        p.error('校准回放需要本地 baseline/semantic.npz。使用 --mode discover 可直接从点云运行。')
    calibrated=baseline.is_file() and a.mode!='discover' and digest(source)==CASE_HASH
    if a.mode=='survey' and not calibrated:p.error('本案测绘参数只适用于探花巷8号原始 LAZ；其他点云请用 discover')
    if calibrated and a.unit_scale!=1:p.error('本案的单位为米')
    a.output.mkdir(parents=True,exist_ok=True)
    name=datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'-'+('测绘复核' if calibrated else '自动候选')
    with tempfile.TemporaryDirectory(dir=a.output,prefix='.working-') as tmp:
        root=Path(tmp).resolve();work=root/'work';work.mkdir();dest=root/'result';dest.mkdir()
        if calibrated:
            from case_run import run
            color=a.color_cloud.resolve() if a.color_cloud else None
            if color is None and (source.parent/'small.las').exists():color=source.parent/'small.las'
            run(source,color,dest,work)
            if cfg:
                from vision import optional_review
                note=optional_review(cfg,dest/"图纸预览/02_N墙同位切片.png",["previous","revised"])
                (dest/"视觉复核.json").write_text(json.dumps(note,ensure_ascii=False,indent=2))
        else:
            from discover import run
            run(source,a.unit_scale,dest,cfg)
        from verify import verify
        print(verify(dest)["status"],flush=True)
        final=a.output.resolve()/name
        os.rename(dest,final)
    print(final)
if __name__=='__main__':main()
