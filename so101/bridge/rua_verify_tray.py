"""RUA-Bridge visual before/after assessment. No actuation or attribution."""
import json,sys,shlex,subprocess
from pathlib import Path
from PIL import Image
import numpy as np
from vision import detect


def check(path, *, red_only=False):
    objs=detect(Image.open(path))['objects']
    keys=('red',) if red_only else ('red','blue','green')
    if any(objs[k]['status']!='ok' for k in (*keys,'tray')):
        raise ValueError('Ambiguous image')
    rim=np.array(objs['tray']['corners'])
    edges=np.roll(rim,-1,axis=0)-rim
    inside=[]
    for key in keys:
        x,y,u,v=objs[key]['box']
        delta=np.array([[x,y],[x,v],[u,y],[u,v]])[:,None,:]-rim
        if np.all(edges[:,0]*delta[:,:,1]-edges[:,1]*delta[:,:,0]>0):
            inside.append(key)
    return dict(inside_projection=inside,objects=objs,checked=list(keys),
                incomplete=[k for k,v in objs.items() if v['status']!='ok'])


def verify(before,after, *, red_only=False,manual_roi=None):
    base=Path(__file__).with_name('rua_regions_worker.py').read_text()
    worker=base+"""
def verify_pair():
    buf=sys.stdin.buffer.read()
    n=int(sys.argv[1])
    images=[Image.open(io.BytesIO(x)).convert('RGB') for x in (buf[:n],buf[n:])]
    infer=load_infer()
    prompt='The image shows the white tray interior. Which single cube color is inside? Return exactly one word: red, blue, green, empty, or unclear.'
    boxes=json.loads(sys.argv[2])
    answers=[infer([dict(role='user',content=[dict(type='image',image=im.crop(box)),dict(type='text',text=prompt)])]) for im,box in zip(images,boxes)]
    print(json.dumps(dict(model=BASE,adapter=str(ADAPTER),prompt=prompt,answers=answers,boxes=boxes)))
verify_pair()
"""
    boxes=[]
    for path in (() if manual_roi else (before,after)):
        corners=check(path,red_only=red_only)['objects']['tray']['corners']
        x,y=zip(*corners)
        boxes.append([max(x[0],x[3]),max(y[0],y[1]),min(x[1],x[2]),min(y[2],y[3])])
    if manual_roi:
        boxes=[manual_roi]*2
    a,b=before.read_bytes(),after.read_bytes()
    cmd=('cd rua_bridge && exec env HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1 '
         'timeout 110 "$HOME/miniconda3/envs/halo-tracker/bin/python" -c '+shlex.quote(worker)+' '+str(len(a))+' '+shlex.quote(json.dumps(boxes)))
    proc=subprocess.run(['ssh','-T','-o','BatchMode=yes','4090-via-a10',cmd],input=a+b,capture_output=True,timeout=125)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors='replace')[-750:])
    r=json.loads(proc.stdout)
    print(r)
    r.update(motion_allowed=False,autonomous_success=False,manual_roi=manual_roi)
    if not manual_roi:
        r.update(before=check(before,red_only=red_only),after=check(after,red_only=red_only))
    (after.parent/'tray-crop-verify.json').write_text(json.dumps(r,indent=2))


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
