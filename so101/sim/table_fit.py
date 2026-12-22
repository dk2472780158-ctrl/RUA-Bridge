"""Fit three coplanar equal square tops. Unit = one cube edge, origin = red.
This plane cannot be applied to the tray rim, desk, or robot base.
"""
import numpy as np

# Clockwise from upper left, on the fixed camera frame of session 1797955094154064000.
CORNERS=np.array([[[875,432],[998,424],[1037,510],[905,522]],
                  [[702,136],[809,136],[822,192],[699,194]],
                  [[1035,774],[1181,762],[1225,880],[1070,896]]],float)
UNIT=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])

def predict(p):
    H=np.r_[p[:8],1].reshape(3,3)
    world=[UNIT]
    for x,y,a in p[8:].reshape(2,3):
        c,s=np.cos(a),np.sin(a)
        world.append(UNIT@np.array([[c,s],[-s,c]])+[x,y])
    q=np.asarray(world)@H[:,:2].T+H[:,2]
    if np.any(q[:,:,2]<.05): raise ValueError('投影无效，请检查角点')
    return q[:,:,:2]/q[:,:,2:],H

def fit(corners):
    uv=np.asarray(corners,float)
    if uv.shape!=(3,4,2) or not np.isfinite(uv).all(): raise ValueError('需要三组角点')
    edges=np.roll(uv,-1,axis=1)-uv
    following=np.roll(edges,-1,axis=1)
    if np.any(edges[:,:,0]*following[:,:,1]-edges[:,:,1]*following[:,:,0]<100):
        raise ValueError('请按左上、右上、右下、左下顺序选顶面')
    centers=uv.mean(axis=1)
    p=np.r_[130.,0.,centers[0,0],0.,90.,centers[0,1],0.,0.,
            np.c_[(centers[1:]-centers[0])/[130.,90.],np.zeros(2)].ravel()]
    for _ in range(40):
        prev,_=predict(p)
        err=(uv-prev).ravel()
        jac=np.stack([((predict(p+v)[0]-prev)/1e-6).ravel() for v in np.eye(len(p))*1e-6],axis=1)
        delta,_,rank,_=np.linalg.lstsq(jac,err,rcond=None)
        if rank<len(p): raise ValueError('角点退化')
        if np.linalg.norm(delta)<1e-7: break
        for factor in (1,.5,.25,.125,.0625):
            candidate=p+factor*delta
            if np.linalg.norm(uv-predict(candidate)[0])<np.linalg.norm(err):
                p=candidate
                break
        else: break
    fitted,H=predict(p)
    centers=np.vstack(([0.,0.],p[8:].reshape(2,3)[:,:2]))
    distances=np.linalg.norm(centers[[1,2,2]]-centers[[0,0,1]],axis=1)
    return dict(red_blue_green=centers.tolist(),distances=distances.tolist(),
                rms_px=float(np.sqrt(np.mean(np.sum((uv-fitted)**2,axis=2)))),
                top_to_pixel=H.tolist(),fitted=fitted.tolist())

if __name__=='__main__':
    print(fit(CORNERS))
