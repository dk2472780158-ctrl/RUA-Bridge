"""Offline plane and tool diagnostics. Never emits commands or calibration approval."""
import json
import numpy as np


def _points(a, width):
    a=np.asarray(a,dtype=float)
    if a.ndim!=2 or a.shape[1]!=width or not np.isfinite(a).all():
        raise ValueError('参考数据维度或数值无效')
    return a


def _norm(x):
    c=x.mean(axis=0)
    scale=np.sqrt(np.mean(np.sum((x-c)**2,axis=1))/2)
    if scale<1e-8:
        raise ValueError('参考点重合')
    return (x-c)/scale,np.array([[1,0,-c[0]],[0,1,-c[1]],[0,0,scale]])/scale


def project(h,uv):
    p=_points(uv,2)
    q=np.c_[p,np.ones(len(p))]@np.asarray(h).T
    if not np.isfinite(q).all() or np.any(abs(q[:,2])<1e-9) or np.ptp(np.sign(q[:,2]))>0:
        raise ValueError('参考点跨越投影奇点')
    return q[:,:2]/q[:,2:]


def plane_fit(train,test):
    """Rows [u,v,x_mm,y_mm]. Check points are never used for fitting."""
    a,b=_points(train,4),_points(test,4)
    if len(a)<4 or len(b)<1:
        raise ValueError('需要至少四个拟合点和一个独立复验点')
    both=np.vstack((a,b))
    for pair in (both[:,:2],both[:,2:]):
        d=np.linalg.norm(pair[:,None]-pair[None,:],axis=2)
        if (d[np.triu_indices(len(pair),1)]<1e-6).any():
            raise ValueError('拟合与复验不能重复使用同一位置')
    px,s=_norm(a[:,:2])
    xy,t=_norm(a[:,2:])
    mat=[]
    for (u,v),(x,y) in zip(px,xy):
        mat.extend([[u,v,1,0,0,0,-u*x,-v*x,-x],[0,0,0,u,v,1,-u*y,-v*y,-y]])
    _,w,vt=np.linalg.svd(mat,full_matrices=len(mat)<9)
    if w[7]<w[0]*1e-7:
        raise ValueError('拟合点共线或几何约束不足')
    h=np.linalg.solve(t,vt[-1].reshape(3,3)@s)
    if np.linalg.cond(h)>1e12:
        raise ValueError('投影矩阵病态')
    err=np.linalg.norm(project(h,both[:,:2])-both[:,2:],axis=1)
    return dict(status='review_only',H=h.tolist(),fit_rms_mm=float(np.sqrt(np.mean(err[:len(a)]**2))),
                check_errors_mm=err[len(a):].tolist(),max_check_mm=float(max(err[len(a):])))


def center_fit(train,test):
    """Rows [width_mm, x,y,z] in gripper_link. No extrapolation."""
    a,b=_points(train,4),_points(test,4)
    a=a[a[:,0].argsort()]
    if len(a)<2 or not len(b) or min(a[:,0])<0 or min(np.diff(a[:,0]))<=0:
        raise ValueError('需要不同开度及独立复验')
    x=b[:,0]
    if np.any((x<=a[0,0])|(x>=a[-1,0])) or np.isclose(x[:,None],a[:,0]).any():
        raise ValueError('抓取中心复验开度须在拟合范围内且独立')
    pred=np.column_stack([np.interp(x,a[:,0],a[:,i]) for i in (1,2,3)])
    errors=np.linalg.norm(pred-b[:,1:],axis=1)
    return dict(status='review_only',curve=a.tolist(),check_errors_mm=errors.tolist(),
                max_check_mm=float(max(errors)))


def evaluate_geometry(folder):
    path=folder/'geometry.json'
    groups={'desk':plane_fit,'cube_top':plane_fit,'grasp_center':center_fit}
    if not path.exists():
        template={k:dict(source='',fit=[],check=[]) for k in groups}
        path.write_text(json.dumps(dict(session=folder.name,groups=template),indent=2))
    data=json.loads(path.read_text())
    if data['session']!=folder.name:
        raise ValueError('参考记录与采集批次不一致')
    result={}
    for key,fn in groups.items():
        item=data['groups'][key]
        if not item['source'].strip() or not item['fit'] or not item['check']:
            result[key]=dict(status='missing',fit=len(item['fit']),check=len(item['check']),
                             source_missing=not bool(item['source'].strip()))
            continue
        try:
            result[key]=fn(item['fit'],item['check'])
        except (ValueError,np.linalg.LinAlgError) as exc:
            result[key]=dict(status='invalid',reason=str(exc))
    return result
