"""Planar image-to-local-mm mapping. Never a camera-to-base transform."""
from pathlib import Path
import json
import numpy as np

def project(H,pts):
    pts=np.asarray(pts,float)
    q=np.c_[pts,np.ones(len(pts))]@H.T
    if (not np.isfinite(q).all() or np.min(abs(q[:,2]))<1e-9 or
            np.any(np.signbit(q[:,2])!=np.signbit(q[0,2]))):
        raise ValueError('投影超出有效区域')
    return q[:,:2]/q[:,2:]

def fit4(px,mm):
    a,b=map(lambda v:np.asarray(v,float),(px,mm))
    rows=[]
    for points in (a,b):
        if points.shape!=(4,2) or not np.isfinite(points).all():
            raise ValueError('需要四对角点')
        edges=np.roll(points,-1,axis=0)-points
        nxt=np.roll(edges,-1,axis=0)
        if np.min(edges[:,0]*nxt[:,1]-edges[:,1]*nxt[:,0])<1:
            raise ValueError('四角请从左上开始，沿顺时针依次点击')
    for (x,y),(u,v) in zip(a,b):
        rows.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
    if np.linalg.cond(rows)>1e11: raise ValueError('角点过于接近或共线')
    H=np.r_[np.linalg.solve(rows,b.ravel()),1].reshape(3,3)
    if not np.allclose(project(H,a),b): raise ValueError('映射异常')
    return H

def check_photo():
    from retake import PHOTO,TOPS
    dims=json.loads(Path(__file__).with_name('tray_dimensions.json').read_text())
    w,h=[10*dims['reported'][k] for k in ['width','length']]
    edge=dims['approx_cube_edge_mm']
    if edge!=10*dims['reported']['height']: raise ValueError('平面高度不一致')
    obs=json.loads((PHOTO.parent/'observations.json').read_text())[-1]
    if obs['frame']!=PHOTO.name: raise ValueError('对应帧不匹配')
    corners=obs['objects']['tray']['corners']
    H=fit4(corners,[[0,0],[w,0],[w,h],[0,h]])
    blocks={}
    for name,pts in zip(['red','blue','green'],TOPS):
        q=project(H,pts)
        lengths=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
        blocks[name]=dict(edges_mm=lengths.round(2).tolist(),max_error_mm=round(float(max(abs(lengths-edge))),2))
    return dict(base_calibrated=False,source=PHOTO.name,reference='tray rim',pixel_to_rim_mm=H.tolist(),
                assumed_height_mm=edge,manual_cube_checks=blocks,
                red_gap_mm=round(float(project(H,TOPS[0])[:,0].min()-w),2))

if __name__=='__main__':
    print(json.dumps(check_photo(),indent=2))

# A4 portrait, local origin at first cross, +x right, +y down.
GRID=np.array([[0,0],[160,0],[160,240],[0,240],
               [80,0],[160,120],[80,240],[0,120],[80,120]],float)

def validate(points):
    p=np.asarray(points,float)
    if p.shape!=(9,2): raise ValueError('需要九个交点')
    H=fit4(p[:4],GRID[:4])
    xy=project(H,p)
    errors=np.linalg.norm(xy[4:]-GRID[4:],axis=1)
    return dict(pixel_to_paper_mm=H.tolist(),pixels=p.tolist(),paper_xy_mm=GRID.tolist(),
                check_errors_mm=errors.tolist(),max_mm=float(errors.max()),
                rms_mm=float(np.sqrt(np.mean(errors**2))),base_calibrated=False,
                plane='paper surface only',robot_command=False)
