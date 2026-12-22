"""Offline surface crossing diagnostics, independent of MuJoCo convex hulls."""
import json
import numpy as np
import mujoco as mj
from encoder_replay import ROOT, angles
from field_bench import current


def triangles(m,d,i):
    g=m.geom_dataid[i]
    if g<0:
        raise ValueError('Need a triangle mesh')
    v,f=m.mesh_vertadr[g],m.mesh_faceadr[g]
    p=m.mesh_vert[v:v+m.mesh_vertnum[g]]@d.geom(i).xmat.reshape(3,3).T+d.geom(i).xpos
    return 1000*p[m.mesh_face[f:f+m.mesh_facenum[g]]]


def crosses(a,b):
    """Strict segment/triangle intersections. Tangency and containment are inconclusive."""
    def dot(x,y):
        return np.einsum('ij,ij->i',x,y)
    e,f=b[:,1]-b[:,0],b[:,2]-b[:,0]
    for j in range(3):
        s=a[:,j]-b[:,0]
        direction=a[:,(j+1)%3]-a[:,j]
        p=np.cross(direction,f)
        q=np.cross(s,e)
        det=dot(e,p)
        scale=np.where(abs(det)>1e-10,det,1.)
        u,v,t=dot(s,p)/scale,dot(direction,q)/scale,dot(f,q)/scale
        eps=1e-7
        if np.any((abs(det)>1e-10)&(u>eps)&(v>eps)&(u+v<1-eps)&(t>eps)&(t<1-eps)):
            return True
    return False


def intersect(a,b):
    for _ in range(2):
        lo=np.maximum(a.min((0,1)),b.min((0,1)))
        hi=np.minimum(a.max((0,1)),b.max((0,1)))
        a=a[((a.max(1)>=lo)&(a.min(1)<=hi)).all(1)]
        if not len(a):
            return False
        a,b=b,a
    lower,upper=b.min(1),b.max(1)
    for k in range(0,len(a),64):
        part=a[k:k+64]
        i,j=np.where(((part.min(1)[:,None]<=upper)&(part.max(1)[:,None]>=lower)).all(2))
        if len(i) and (crosses(part[i],b[j]) or crosses(b[j],part[i])):
            return True
    return False


def meshes(m,body):
    return {m.mesh(g).name:i for i,g in enumerate(m.geom_dataid)
            if g>=0 and m.body(m.geom_bodyid[i]).name==body}


def check(b,q):
    m,d=b.m,b.reset()
    d.qpos[:5]=q
    mj.mj_forward(m,d)
    i=meshes(m,'shoulder_link')['sts3215_03a_v1']
    motor=triangles(m,d,i)
    rows=[]
    for name,j in meshes(m,'lower_arm_link').items():
        rows.append(dict(mesh=name,hull_mm=round(1000*mj.mj_geomDistance(m,d,i,j,1,None),4),
                         crossing=intersect(motor,triangles(m,d,j))))
    return rows


def main():
    folder=ROOT/'field/calibration-backups/1797962044582'
    session=ROOT/'field/mac-sessions/b7e30486-0b3e-4de2-a7b1-6dde7e2a8a32'
    ticks=json.loads((session/'observation.json').read_text())['raw_ticks']
    hold=json.loads((folder/'hold-replay.json').read_text())['median_ticks']
    b=current()
    out=[]
    for fname,key,l,h in [('config','axes','minimum','maximum'),('so101-calibration-v1','joints','raw_min','raw_max')]:
        axes=json.loads((folder/(fname+'.json')).read_text())[key][:5]
        limits=[[a[l],a[h]] for a in axes]
        for label,raw in [('fold',ticks),('hold',hold)]:
            q=np.radians(angles(raw[:5],limits))
            row=dict(pose=label,source=fname,deg=np.degrees(q).tolist(),parts=check(b,q))
            out.append(row)
            print(label,fname,row['parts'],flush=True)
    (session/'fold-geometry.json').write_text(json.dumps(dict(rows=out,motion_allowed=False,
        method='Strict triangle crossings only. Absence does not prove clearance.'),indent=2)+'\n')


if __name__=='__main__':
    main()
