"""Read-only two-view red block check for this SO-101 camera mount.
Only image measurements. Occlusion, depth and perspective preclude motion targets.
"""
import json
import time
from PIL import Image
import numpy as np
from vision import components, detect, FIELD, S


def measure(im, *, diagnostic=False):
    if im.size != (1280, 720):
        raise ValueError('Unexpected wrist camera resolution')
    rgb=np.asarray(im.convert('RGB').resize((320,180)),dtype=int)
    r,g,b=rgb.transpose(2,0,1)
    reds=[p for p in components((r>125)&(r-g>70)&(r-b>60)) if len(p)>450]
    if len(reds)!=1:
        return {'status':'red_missing_or_ambiguous'}
    lo,hi=reds[0].min(0)-S//2,reds[0].max(0)+S//2
    if (lo<=4).any() or (hi>=np.array(im.size)-4).any():
        return {'status':'red_clipped'}
    # The two black jaws enter from the bottom. Reject merged silhouettes.
    jaws=[]
    for pts in components(rgb.max(2)<78):
        if pts[:,1].max()<714 or len(pts)<500:
            continue
        y=int(pts[:,1].min())
        if not 320<y<630:
            continue
        tip=pts[pts[:,1]<=y+8]
        jaws.append([float(np.median(tip[:,0])),y])
    jaws.sort()
    if len(jaws)!=2:
        return {'status':'jaw_pair_missing'}
    (x1,y1),(x2,y2)=jaws
    status='ok'
    if not (300<x1<x2<910 and 24<x2-x1<450 and abs(y1-y2)<60):
        if not (diagnostic and 510<x1<590 and 910<=x2<1100 and abs(y1-y2)<30):
            return {'status':'jaw_geometry_uncertain'}
        status='wide_unverified'
    mid=(x1+x2)/2
    red_x=float((lo[0]+hi[0])/2)
    return dict(status=status,tip_px=jaws,jaw_mid_x_px=mid,
                visible_red_box_px=np.r_[lo,hi].tolist(),
                red_box_mid_x_px=red_x,dx_px=red_x-mid)


def summarize(rows):
    valid=[x for x in rows if x['status']=='ok']
    report=dict(samples=len(rows),valid=len(valid),motion_allowed=False,
                units='wrist image pixels, positive right',depth_verified=False)
    if len(valid)<5 or len(valid)!=len(rows):
        return dict(report,status='insufficient_observations')
    values=np.array([x['dx_px'] for x in valid])
    return dict(report,status='measured',median_dx_px=float(np.median(values)),
                range_px=[float(values.min()),float(values.max())])


def capture():
    from preview import start, receive
    folder=FIELD/'wrist-check'/str(time.time_ns())
    folder.mkdir(parents=True)
    def save(role,ts,now,im,raw):
        (folder/f'{role}-{ts}.jpg').write_bytes(raw)
    receive(start(5),save)
    rows=[]
    for file in sorted(folder.glob('wrist-*.jpg')):
        with Image.open(file) as im:
            rows.append(dict(frame=file.name,**measure(im)))
    fixed=[]
    for file in sorted(folder.glob('fixed-*.jpg')):
        with Image.open(file) as im:
            fixed.append(detect(im)['objects'])
    report=summarize(rows)
    report.update(fixed_frames=len(fixed),fixed_ok={k:sum(obj[k]['status']=='ok' for obj in fixed)
                  for k in ('red','blue','green','tray')})
    (folder/'report.json').write_text(json.dumps(dict(summary=report,rows=rows),indent=2))
    print(folder,report)


if __name__=='__main__':
    capture()
