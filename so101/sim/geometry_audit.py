"""Offline SO-101 geometry audit. No device access, no target commands."""
import json
from encoder_replay import ROOT, angles, fixed_clearance, mj, np


def mesh(m,d,name,frame=None):
    ids=[i for i,g in enumerate(m.geom_dataid) if g>=0 and m.mesh(g).name==name]
    if len(ids)!=1:
        raise ValueError('Need exactly one mesh '+name)
    i=ids[0]
    g=m.geom_dataid[i]
    v,f=m.mesh_vertadr[g],m.mesh_faceadr[g]
    verts=m.mesh_vert[v:v+m.mesh_vertnum[g]]
    p=verts@d.geom(i).xmat.reshape(3,3).T+d.geom(i).xpos
    if frame:
        b=d.body(frame)
        p=(p-b.xpos)@b.xmat.reshape(3,3)
    return p*1000,m.mesh_face[f:f+m.mesh_facenum[g]]


def slice_x(p,faces,y,z):
    # Barycentric intersection of a line parallel to X with each mesh triangle.
    a,b,c=p[faces].transpose(1,0,2)
    u,v=b-a,c-a
    det=u[:,1]*v[:,2]-u[:,2]*v[:,1]
    valid=np.abs(det)>1e-10
    u,v,a,det=(q[valid] for q in (u,v,a,det))
    dy,dz=y-a[:,1],z-a[:,2]
    s=(dy*v[:,2]-dz*v[:,1])/det
    t=(dz*u[:,1]-dy*u[:,2])/det
    keep=(s>=-1e-8)&(t>=-1e-8)&(s+t<=1+1e-8)
    if not np.any(keep):
        raise ValueError('No mesh crossing at requested depth')
    return (a[:,0]+s*u[:,0]+t*v[:,0])[keep]


def finger(m,d,q,y=.85,z=-94.):
    d.qpos[5]=q
    mj.mj_forward(m,d)
    fixed,moving=[mesh(m,d,k,'gripper_link') for k in ('fixed_finger','moving_finger')]
    left=float(max(slice_x(*fixed,y,z)))
    right=float(min(slice_x(*moving,y,z)))
    return dict(angle_rad=q,depth_mm=z,fixed_x=left,moving_x=right,
                gap_mm=right-left,center_x_mm=(left+right)/2)


def audit(snapshot):
    data=json.loads(snapshot.read_text())
    rows=data['registers'][:5]
    m=mj.MjModel.from_xml_path(str(ROOT/'我的实验'/'场景-05.xml'))
    d=mj.MjData(m)
    if [r['name'] for r in rows]!=[m.joint(i).name for i in range(5)]:
        raise ValueError('Model does not match')
    deg=angles([a['position'] for a in rows],[[a['minimum'],a['maximum']] for a in rows])
    d.qpos[:5]=np.deg2rad(deg)
    mj.mj_forward(m,d)
    p,_=mesh(m,d,'base_so101_v2')
    desk=(d.geom('desk').xpos[2]+m.geom('desk').size[2])*1000
    delta=float(desk-p[:,2].min())
    limits=np.degrees(m.jnt_range[2])
    sweep=[]
    for tag,elbow in [('unmodified',deg[2]),('model_upper_only',limits[1])]:
        d.qpos[2]=np.deg2rad(elbow)
        mj.mj_forward(m,d)
        gap=fixed_clearance(m,d)
        sweep.append(dict(case=tag,elbow_deg=float(elbow),clearance_mm=gap,
                          if_base_lowest_vertex_on_desk_mm=gap+delta))
    d.qpos[:5]=np.deg2rad(deg)
    sensitivity=[]
    for i in range(5):
        vals=[]
        for offset in (-.05,.05):
            d.qpos[i]=np.deg2rad(deg[i]+offset)
            mj.mj_forward(m,d)
            vals.append(fixed_clearance(m,d))
        d.qpos[i]=np.deg2rad(deg[i])
        sensitivity.append(dict(joint=m.joint(i).name,mm_per_degree=(vals[1]-vals[0])/.1))
    section=[finger(m,d,q,z=z) for q in (0.,.345,.53,.60) for z in (-90.,-94.,-98.)]
    return dict(snapshot=snapshot.name,motion_allowed=False,calibration_verified=False,
                table_z_mm=float(desk),lowest_base_vertex_mm=float(p[:,2].min()),
                hypothetical_mount_shift_mm=delta,clearance_cases=sweep,sensitivity=sensitivity,
                finger_sections=section,nominal_pick_x_mm=16.,
                note='Unloaded triangle mesh at local y=0.85 mm. Not a measured opening or a contact model.')


if __name__=='__main__':
    result=audit(ROOT/'field/servo-config-1797960932167.json')
    print(result['clearance_cases'])
    print(result['sensitivity'])
    for row in result['finger_sections']:
        print(row['angle_rad'],row['depth_mm'],round(row['gap_mm'],2),round(row['center_x_mm'],2))
    (ROOT/'M4-16-geometry.json').write_text(json.dumps(result,indent=2)+'\n')
