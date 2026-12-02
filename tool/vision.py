"""Optional, explicitly configured, OpenAI-compatible visual review."""
import base64
import json
import os
import urllib.request
from urllib.parse import urlparse
def request(base, route, env_name, body=None):
    host=urlparse(base)
    if host.scheme!='https' and not (host.scheme=='http' and host.hostname in ('localhost','127.0.0.1','::1')):
        raise ValueError('远程 API 需 HTTPS，本地服务可使用 HTTP。')
    headers={'Content-Type':'application/json'}
    if env_name and os.getenv(env_name):headers['Authorization']='Bearer '+os.environ[env_name]
    req=urllib.request.Request(base.rstrip('/')+'/'+route,headers=headers,data=json.dumps(body).encode() if body is not None else None)
    with urllib.request.urlopen(req,timeout=90) as response:return json.load(response)
def models(cfg):
    return [m['id'] for m in request(cfg['base_url'],'models',cfg.get('key_env'))['data']]
def review(cfg,png,allowed):
    image='data:image/png;base64,'+base64.b64encode(png).decode()
    msg='检查同一建筑切片的候选拟合。依照测点与连续墙身选择优先核查的版本。只返回 JSON，包含 candidate 和 reason。可选 candidate 为 '+', '.join(allowed)
    data=request(cfg['base_url'],'chat/completions',cfg.get('key_env'),{'model':cfg['model'],'messages':[{'role':'user','content':[{'type':'text','text':msg},{'type':'image_url','image_url':{'url':image}}]}]})
    s=data['choices'][0]['message']['content'].strip()
    if s.startswith('```'):s=s.split('\n',1)[1].rsplit('```',1)[0]
    val=json.loads(s)
    if val.get('candidate') not in allowed:raise ValueError('模型返回了不存在的候选编号。')
    return {'candidate':val['candidate'],'reason':str(val.get('reason',''))[:1000]}

def optional_review(cfg,path,allowed):
    if not cfg:return None
    from PIL import Image
    from io import BytesIO
    try:
        with Image.open(path) as im:
            im.thumbnail((1600,1600));out=BytesIO();im.save(out,format='PNG')
        return dict(model=cfg['model'],**review(cfg,out.getvalue(),allowed))
    except Exception as error:
        return dict(status='视觉复核未完成',error=type(error).__name__,model=cfg.get('model'))
