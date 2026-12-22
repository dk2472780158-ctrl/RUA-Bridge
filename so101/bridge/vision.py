"""Fixed-camera pixel observations only. No robot or simulation commands."""
from pathlib import Path
from PIL import Image, ImageFilter
import numpy as np
import json

FIELD=Path(__file__).resolve().parents[1]/'field'
S=4

def components(mask):
    # Connected runs on a downsampled mask.
    pending=set(zip(*np.nonzero(mask)))
    while pending:
        seed=pending.pop()
        todo=[seed]
        pts=[]
        while todo:
            y,x=todo.pop()
            pts.append((x,y))
            for q in ((y+1,x),(y-1,x),(y,x-1),(y,x+1)):
                if q in pending:
                    pending.remove(q)
                    todo.append(q)
        if len(pts)>180:
            yield (np.array(pts,dtype=int)*S+S//2)

def masks(im):
    rgb=np.asarray(im.convert('RGB').resize((480,270)).filter(ImageFilter.GaussianBlur(.7)),dtype=int)
    r,g,b=rgb.transpose(2,0,1)
    return {'red':(r>100)&(r-g>60)&(r-b>60),
            'blue':(b>80)&(b-r>55)&(b-g>42),
            'green':(g>70)&(g-r>34)&(g-b>18)},rgb.mean(axis=2)

def rim(gray,seed=205):
    # Search this fixed camera's tray area. Each rim side must be brighter
    # than the adjacent shadow. Fit four independent sloped lines.
    def side(a,center,span,lo,hi,direction,slopes,ridge=False):
        x=np.arange(center-span,center+span,2)
        offsets=np.arange(lo,hi,2)
        y=np.rint(offsets[None,:,None]+slopes[:,None,None]*(x-center)).astype(int)
        values=a[y,x]
        response=np.minimum(values-a[y+direction*4,x],45)+.35*(values-185)
        if ridge: response=values-a[y-4,x]+.25*(values-185)+.25*response
        score=response.mean(2)
        i,j=np.unravel_index(np.argmax(score),score.shape)
        return float(slopes[i]),float(offsets[j]-slopes[i]*center),round(float(score[i,j]),1)
    # Find a white region in the left workspace as a search seed.
    crop=gray[65:210,60:195]
    yy,xx=np.nonzero(crop>seed)
    if len(xx)<450: return None
    cy=int(np.median(yy))+65
    cx=int(np.median(xx))+60+14
    if not (95<=cx<=180 and 105<=cy<=190): return None
    vs=np.arange(-.35,.62,.025)
    hs=np.arange(-.48,.25,.025)
    L=side(gray.T,cy,32,cx-78,cx-15,-1,vs)
    R=side(gray.T,cy,32,cx+35,cx+85,1,vs,True)
    T=side(gray,cx,28,cy-78,cy-12,-1,hs)
    B=side(gray,cx,28,cy+29,min(cy+84,242),1,hs[abs(hs-T[0])<.09])
    def cross(v,h):
        x=(v[1]+v[0]*h[1])/(1-v[0]*h[0])
        return [round(x*S+2),round((h[0]*x+h[1])*S+2)]
    poly=np.array([cross(L,T),cross(R,T),cross(R,B),cross(L,B)])
    return poly,[q[2] for q in (L,R,T,B)]

def detect(im):
    if im.size!=(1920,1080):
        raise ValueError('需要 1920 × 1080 固定相机画面')
    colors,gray=masks(im)
    objects={}
    for name,mask in colors.items():
        candidates=[]
        for points in components(mask):
            lo=points.min(0)-2
            hi=points.max(0)+2
            w,h=hi-lo
            if not(75<=w<=310 and 64<=h<=330 and len(points)*16>.38*w*h): continue
            truncated=bool((lo<=4).any() or (hi>=np.array(im.size)-4).any())
            if not truncated and (min(w,h)<96 or not .55<w/h<1.55): continue
            candidates.append(dict(status='clipped' if truncated else 'ok',
                box=np.r_[lo,hi].tolist(),pixel=None if truncated else ((lo+hi)/2).tolist()))
        objects[name]=candidates[0] if len(candidates)==1 else dict(
            status='ambiguous' if candidates else 'missing',pixel=None)
    # Recover a translated search window only when both visible blocks agree.
    # This offset is a detection hint and cannot update camera extrinsics.
    tray=rim(gray)
    red,blue=objects['red']['pixel'],objects['blue']['pixel']
    if tray is None and red and blue:
        shifts=np.array([red,blue])-[[878,560],[758,306]]
        dx,dy=np.rint(shifts.mean(axis=0)/S).astype(int)
        if (np.max(np.abs(shifts[0]-shifts[1]))<=24 and
                10<=dx<=160 and -40<=dy<=40):
            window=np.zeros_like(gray)
            y0,y1=max(0,-dy),min(len(gray),len(gray)-dy)
            window[y0:y1,:gray.shape[1]-dx]=gray[y0+dy:y1+dy,dx:]
            candidate=rim(window,seed=185)
            if candidate is not None:
                poly,scores=candidate
                tray=(poly+S*np.array([dx,dy]),scores)
    objects['tray']=dict(status='missing',pixel=None)
    if tray is not None:
        poly,scores=tray
        lengths=np.linalg.norm(np.roll(poly,1,axis=0)-poly,axis=1)
        if min(scores)>12 and np.all((lengths>240)&(lengths<600)) and np.all((poly>0)&(poly<im.size)):
            objects['tray']=dict(status='ok',pixel=poly.mean(0).tolist(),corners=poly.tolist(),contrast=scores)
    return dict(objects=objects,all_visible=all(v['status']=='ok' for v in objects.values()),
                units='pixel',reference='color bounding box or mean rim corners',robot_command=False)

def batch(folder):
    rows=[]
    for file in sorted(folder.glob('*.jpg')):
        with Image.open(file) as im:
            rows.append(dict(frame=file.name,**detect(im)))
    if not rows: raise ValueError('未收到固定相机帧')
    (folder/'observations.json').write_text(json.dumps(rows,indent=2))
    return rows

def capture():
    import time
    from preview import receive,start
    folder=FIELD/'vision'/str(time.time_ns())
    folder.mkdir(parents=True)
    def save(role,ts,now,im,raw):
        if role=='fixed': (folder/f'{ts}.jpg').write_bytes(raw)
    receive(start(4),save)
    return folder,batch(folder)
