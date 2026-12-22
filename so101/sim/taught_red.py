"""Offline replay of two operator-labeled poses. No serial I/O or command export."""
import json
import numpy as np
import mujoco as mj
from fold_fit import project, ROOT
from three_site import site
from front import Front
from tray_check import inspect
from pick import pose

FOLDER=ROOT/'field/teach-red/1797964568406316000'


def load():
    r=[json.loads(l) for l in (FOLDER/'passive.jsonl').read_text().splitlines()]
    labels=json.loads((FOLDER/'reviewed.json').read_text())['operator_labels']
    idx=[]
    for key in ['at_red','above_tray']:
        p=labels[key]
        i,=[i for i,x in enumerate(r) if x['end_ms']==p['end_ms'] and x['raw_ticks']==p['raw_ticks']]
        idx.append(i)
    t=np.array([x['start_ms'] for x in r])
    if idx[0]>=idx[1] or np.any((np.diff(t)<=0)|(np.diff(t)>300)) or any(
            x['model']!=777 or x['torque_enable']!=[0]*6 for x in r):
        raise ValueError('Invalid passive sequence')
    a=np.array([x['raw_ticks'] for x in r])
    departure=idx[0]+np.flatnonzero(np.max(abs(a[idx[0]:,:5]-a[idx[0],:5]),axis=1)>12)[0]
    axes=json.loads((ROOT/'field/so101-calibration-v1.json').read_text())['joints']
    limits=np.array([[v['raw_min'],v['raw_max']] for v in axes[:5]])
    return a,(t-t[0])/1000,idx,int(departure),limits


def point(m,d,q):
    d.qpos[:5]=q
    mj.mj_forward(m,d)
    g=d.body('gripper_link')
    return (g.xpos+g.xmat.reshape(3,3)@np.array([.016,.00085,-.094]))*1000


def replay(b,path,close=.345,wide=.53,offset=(0,0),retreat=False,release=.72):
    m,d=b.m,b.reset()
    fingers={i for i,g in enumerate(m.geom_dataid) if g>=0 and m.mesh(g).name in ('fixed_finger','moving_finger')}
    arm={i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name not in
         ('world','base_link','white_tray','red_block','blue_block','green_block')}
    walls={m.geom(k).id for k in ('x1','x-1','y1','y-1')}
    other={m.geom(k).id for k in ('blue','green')}
    red=m.geom('red').id
    desk=m.geom('desk').id
    q0=path[0]
    start_xyz=point(m,d,q0)
    pre=pose(m,*(start_xyz[:2]*.001),.07,wide,tilt=.25)[:5]
    d=b.reset()
    if retreat:
        end_xyz=point(m,d,path[-1])
        back=pose(m,*(end_xyz[:2]*.001),.095,release,tilt=.25)
        d=b.reset()
    addr=m.jnt_qposadr[m.body('red_block').jntadr[0]]
    d.qpos[addr:addr+2]+=np.asarray(offset)*.001
    mj.mj_forward(m,d)
    start=d.ctrl.copy()
    segments=[('approach',2.,np.r_[pre,wide]),('lower',1.,np.r_[q0,wide]),
              ('settle',.3,np.r_[q0,wide]),('close',.55,np.r_[q0,close])]
    segments.extend(('transfer',.18,np.r_[q,close]) for q in path[1:])
    segments.extend([('pause',.35,np.r_[path[-1],close]),('release',.5,np.r_[path[-1],release]),
                     ('verify',1.,np.r_[path[-1],release])])
    if retreat:
        segments.insert(-1,('retreat',.9,back))
        segments[-1]=('verify',1.,back)
    hits=set()
    held=best=stable=0
    peak=0.
    frames=[]
    for name,seconds,end in segments:
        for u in np.linspace(0,1,round(seconds/b.dt)+1)[1:]:
            cmd=start+(end-start)*(u*u*(3-2*u))+d.qfrc_bias[:6]/m.actuator_gainprm[:,0]
            if not np.all((cmd>=m.actuator_ctrlrange[:,0])&(cmd<=m.actuator_ctrlrange[:,1])):
                raise ValueError('Model command out of range')
            d.ctrl[:]=cmd
            mj.mj_step(m,d)
            mj.mj_forward(m,d)
            if np.any((d.qpos[:6]<m.jnt_range[:6,0])|(d.qpos[:6]>m.jnt_range[:6,1])):
                hits.add('joint_limit')
            touch=set()
            for c in d.contact:
                if c.efc_address<0: continue
                pair=set(c.geom.tolist())
                if red in pair:
                    touch.update(pair&fingers)
                    if pair&walls and name=='transfer': hits.add('red_rim')
                if pair&arm:
                    if pair&other: hits.add('other_cube')
                    if pair&walls: hits.add('arm_rim')
                    if desk in pair: hits.add('desk')
                    if pair<=arm: hits.add('self')
            z=d.geom('red').xpos[2]
            held=held+1 if len(touch)==2 and z>.055 else 0
            best=max(held,best)
            if held and z>peak:
                peak=z
                peak_frame=d.qpos.copy()
            stable=stable+1 if name=='verify' and inspect(m,d,'red') else 0
        if name=='close': frames.append(d.qpos.copy())
        start=end.copy()
    if peak>0: frames.append(peak_frame)
    frames.append(d.qpos.copy())
    return dict(success=bool(best*b.dt>=.2 and stable*b.dt>=.3 and not hits),contacts=sorted(hits),
                lift_s=best*b.dt,peak_mm=round(peak*1000,1),stable_s=stable*b.dt,
                final_red_mm=(d.geom('red').xpos*1000).round(1).tolist()),frames


def setup(cap=np.pi/2):
    b,_,layout=site()
    a,t,(first,last),dep,lim=load()
    q=project(a[:,:5],lim,b.m,cap)
    path=np.vstack([q[first],q[dep:last+1]])
    d=b.reset()
    xyz=np.array([point(b.m,d,p) for p in path])
    aligned={k:(np.array(v)+xyz[0,:2]-layout['red_block']).tolist() for k,v in layout.items()}
    info=dict(at_red_s=t[first],depart_s=t[dep],tray_s=t[last],
              jaw_range_during_transfer=[int(a[first:last+1,5].min()),int(a[first:last+1,5].max())],
              start_mm=xyz[0].round(1).tolist(),end_mm=xyz[-1].round(1).tolist(),
              max_height_mm=round(float(max(xyz[:,2])),1))
    return b,Front(layout_mm=aligned,tray_width_mm=90),path,info


def refine(b,path,height=79,tilt=.25,bias_mm=-1.):
    m,d=b.m,b.reset()
    xyz=np.array([point(m,d,p) for p in path])
    # Retain the taught horizontal route. Rise vertically before crossing the rim.
    xy=xyz[:,:2]-xyz[0,:2]+b.pos['red'][:2]*1000
    xy[:,0]+=bias_mm
    draw=[[*xy[0],22]]
    for z in np.linspace(22,height,7)[1:]:
        draw.append([*xy[0],z])
    for p,z in zip(xy[1:],xyz[1:,2]):
        draw.append([*p,max(z,height)])
    return np.array([pose(m,x*.001,y*.001,z*.001,.53,tilt=tilt)[:5] for x,y,z in draw])


def main():
    from front import front_camera
    from PIL import Image
    b,c,path,info=setup()
    report=dict(bias_mm=-1,simulation_only=True,motion_allowed=False,teaching=info,
                assumptions='Unverified 90 degree elbow endpoint, two hypothetical layouts, simulated open/close, no physical startup. Offsets perturb only red relative to planner.',
                cases=[])
    for label,scene in [('photo',b),('anchored',c)]:
        old,_=replay(scene,path)
        plan=refine(scene,path)
        results=[]
        for x,y in [(0,0),(3,0),(-3,0),(0,3),(0,-3),(5,0),(-5,0),(0,5),(0,-5),(-3,-3),(-3,3),(3,-3),(3,3)]:
            try:
                result,frames=replay(scene,plan,offset=(x,y),retreat=True)
            except ValueError as e:
                if str(e)!='Model command out of range': raise
                result,frames=dict(success=False,error=str(e)),[]
            results.append(dict(dx=x,dy=y,**result))
            if label=='photo' and not x and not y and result['success']:
                d=scene.reset()
                camera=front_camera()
                camera.azimuth=140
                camera.lookat[:]=[.26,0,.025]
                camera.distance=.67
                with mj.Renderer(scene.m,340,500) as renderer:
                    for name,q in zip(['close','carry','finish'],frames,strict=True):
                        d.qpos[:]=q
                        mj.mj_forward(scene.m,d)
                        renderer.update_scene(d,camera=camera)
                        Image.fromarray(renderer.render()).save(FOLDER/(name+'.png'))
        print(label,old,results[0],[(r['dx'],r['dy']) for r in results if not r['success']],flush=True)
        report['cases'].append(dict(layout=label,unmodified_transfer=old,refined=results))
    (FOLDER/'replay.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
