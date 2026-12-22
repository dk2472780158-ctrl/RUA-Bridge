"""M2-03. Offline dynamics only. Known block coordinates, no camera or USB."""
import json
import numpy as np
import mujoco as mj
from switch_bench import Bench, valid
from tray_check import inspect, opening, COLORS, HOLD

def pose(m,x,y,z,grip=.6,tilt=0,roll=0):
    # The grasp centre is offset towards the moving finger in the wrist frame.
    offset=m.geom("red").size[0]-.004
    w=mj.MjData(m)
    a=-np.arctan2(y,x)
    q=np.array([a,.3,.1,1.,a+.0487,grip])
    for _ in range(15):
        w.qpos[:6]=q
        mj.mj_forward(m,w)
        f=w.body('gripper_link')
        R=f.xmat.reshape(3,3)
        p=f.xpos+R@np.array([offset,.00085,-.094])
        J=np.empty((3,m.nv))
        mj.mj_jac(m,w,J,None,p,f.id)
        err=np.r_[np.array([x,y,z])-p,np.pi/2-tilt-sum(q[1:4]),q[0]+.0487+roll-q[4]]
        if np.linalg.norm(err)<1e-7: break
        q[:5]+=np.linalg.solve(np.vstack([J[:,:5],[0,1,1,1,0],[-1,0,0,0,1]]),err)
    else:
        raise ValueError("抓取姿态求解未收敛")
    # Canonicalize equivalent revolutions before applying actuator limits.
    if np.any(np.abs(q[:5])>np.pi):
        q[:5]=np.arctan2(np.sin(q[:5]),np.cos(q[:5]))
    return q

def waypoints(b,color,close):
    m=b.m
    x,y=b.pos[color][:2]
    green=color=='green'
    front=hasattr(b,"tilt")
    delta=m.geom(color).size[0]-.015
    wide=.6+36*delta
    # Keep the moving jaw inside the 20 mm gap before the near tray wall.
    if front and color=="red": wide=.53
    top_z=.065+delta
    top=pose(m,x,y,top_z,wide,tilt=max(.12,b.tilt) if front else (.31 if green else .10))
    low=pose(m,x,y,.017+delta,wide,tilt=b.tilt if front else (.14 if green else 0))
    pin=low.copy()
    pin[5]=close
    lift=top.copy()
    lift[5]=close
    end=pose(m,*b.drop,.079,close,tilt=.20) if front else pose(m,.235,.196,.092,close,tilt=.34)
    release=end.copy()
    release[5]=.65+36*delta
    return [('接近',1.4,top),('对准',.25,top),('下降',.85,low),('稳定',.3,low),
            ('夹紧',.5,pin),('持物',.2,pin),('抬升',.8,lift),('确认',.15,lift),
            ('转运',1.65,end),('盒上',.3,end),('松开',.4,release),('验收',.9,release)]

def run(*args,**kwargs):
    steps=rollout(*args,**kwargs)
    while True:
        try: next(steps)
        except StopIteration as end: return end.value

def rollout(b,target,when=None,mode='E',close=None,offset_mm=(0,0),*,interrupt=None):
    """Yield only after MuJoCo advances. Pausing here preserves all dynamic state."""
    if target not in COLORS or mode not in ('A','B','C','E'):
        raise ValueError('未知实验条件')
    m=b.m
    d=b.reset()
    # Perturb only the initial condition. Planner still sees the nominal layout.
    initial=target
    if interrupt is not None:
        if when is not None or target=='red': raise ValueError('invalid late switch')
        initial='red'
    adr=m.jnt_qposadr[m.body(initial+'_block').jntadr[0]]
    d.qpos[adr:adr+2]+=np.asarray(offset_mm)*.001
    mj.mj_forward(m,d)
    dt=b.dt
    goal=target if when is None or mode!='A' else 'red'
    if close is None: close=round(.225+24*(m.geom(target).size[0]-.015),6)
    plan=waypoints(b,goal,close)
    if interrupt is not None:
        plan=waypoints(b,'red',close)[:8]
    start=d.ctrl.copy()
    v=np.zeros(6)
    coeff=(0,0,0)
    if when is not None:
        if not .2<=when<=1.4 or target=='red':
            raise ValueError('只支持接近阶段从红块切换')
        switch=round(when/dt)
        red=waypoints(b,'red',close)[0]
        if mode=='E':
            coeff=json.loads((b.folder/'08_coefficients.json').read_text())
            if not valid(coeff):
                raise ValueError('请检查第 08 关系数')
        if mode!='A':
            wait=1.4 if mode=='B' else switch*dt
            plan.insert(0,('接近红块',wait,red[2]))
    fingers={i for i,g in enumerate(m.geom_dataid) if g>=0 and m.mesh(g).name in ('fixed_finger','moving_finger')}
    assert len(fingers)==2
    desk=m.geom('desk').id
    cube=m.geom(target).id
    others=[k for k in COLORS if k!=target]
    ticks=grasp=best=0
    peak=0.
    hit=False
    over=0.
    frames=[]
    rim_gap=None
    wall_touch=False
    finger_wall=set()
    walls={m.geom(k).id for k in ('x1','x-1','y1','y-1')}
    lip=m.geom('x1').pos[2]+m.geom('x1').size[2]
    inner=opening(m)
    outer=m.geom('floor').size[:2]
    for idx,(name,duration,dest) in enumerate(plan):
        n=round(duration/dt)
        if idx==1 and when is not None:
            if mode=='C':
                start=d.qpos[:6].copy()
            if mode=='E':
                v=d.qvel[:6].copy()
        for i in range(n):
            u=(i+1)*dt/(1.4 if name=='接近红块' else duration)
            ref=start+(dest-start)*u*u*(3-2*u)
            if idx==1 and mode=='E':
                a,h,c=coeff
                ref+=duration*v*(a*u+h*u*u+c*u**3)
            cmd=ref+d.qfrc_bias[:6]/m.actuator_gainprm[:,0]
            if not np.all((cmd>=m.actuator_ctrlrange[:,0])&(cmd<=m.actuator_ctrlrange[:,1])):
                raise ValueError('仿真控制量超出范围')
            d.ctrl[:]=cmd
            b.step(m,d)
            mj.mj_forward(m,d)
            q=d.qpos[:6]
            over=max(over,float(np.max(m.jnt_range[:6,0]-q)),float(np.max(q-m.jnt_range[:6,1])))
            contacts=set()
            for contact in d.contact:
                if contact.efc_address<0: continue
                pair=set(contact.geom.tolist())
                if walls & pair and fingers & pair: finger_wall.add(name)
                if cube in pair: contacts.update(fingers & pair)
                if name in ('转运','盒上') and walls & pair and (cube in pair or fingers & pair):
                    wall_touch=True
                if desk in pair and fingers & pair: hit=True
            z=float(d.geom(target).xpos[2])
            if name in ('转运','盒上'):
                obj=d.geom(target)
                half=np.abs(obj.xmat.reshape(3,3))@m.geom(target).size
                xy=np.abs(obj.xpos[:2]-d.geom('floor').xpos[:2])
                if np.all(xy-half[:2]<=outer) and np.any(xy+half[:2]>=inner):
                    gap=float(z-half[2]-lip)
                    rim_gap=gap if rim_gap is None else min(rim_gap,gap)
            held=len(contacts)==2 and z>=.055
            grasp=grasp+1 if held else 0
            best=max(best,grasp)
            if held: peak=max(peak,z)
            ok=name in ('松开','验收') and inspect(m,d,target) and all(
                np.any(np.abs(d.geom(k).xpos[:2]-d.geom('floor').xpos[:2]) >
                    opening(m)+(np.abs(d.geom(k).xmat.reshape(3,3))@m.geom(k).size)[:2])
                for k in others)
            ticks=ticks+1 if ok else 0
            frames.append((d.time,name,d.qpos.copy(),len(contacts),z,ticks*dt))
            if interrupt is not None:
                interrupt.observe(d,name)
            yield frames[-1]
        start=ref.copy()
        if interrupt is not None and idx==7:
            plan.extend(interrupt.decide(b,goal,close))
        elif interrupt is not None and name=='复查':
            plan.extend(interrupt.resume(b,goal,close))
    result=dict(offset_mm=offset_mm,target=target,mode=mode if when is not None else 'direct',switch_s=when,
                close=close,duration_s=round(d.time,3),dual_lift_s=round(best*dt,3),
                held_peak_mm=round(peak*1000,2),stable_s=round(ticks*dt,3),
                finger_desk=hit,limit_excess_rad=over,
                success=bool(best*dt>=.2 and ticks*dt>=HOLD and not hit and over==0))
    if hasattr(b,'tilt'):
        result.update(finger_wall_phases=sorted(finger_wall),transfer_wall_touch=wall_touch,
                      transfer_aabb_gap_mm=None if rim_gap is None else round(1000*rim_gap,2))
        result['success']=result['success'] and not wall_touch and not finger_wall
    if interrupt is not None:
        interrupt.score(result)
    return result,frames

if __name__=='__main__':
    b=Bench()
    cases=[(k,) for k in COLORS]+[(k,t,s) for k in COLORS[1:] for t in (.3,.6,1.2) for s in 'ABCE']
    cases.append(('red',None,'E',.6))
    cases.extend((k,.6,'E',.225,xy) for k in COLORS[1:] for r in (3,6,10)
                 for xy in [(r,0),(-r,0),(0,r),(0,-r)])
    rows=[]
    for args in cases:
        row,_=run(b,*args)
        print(row)
        rows.append(row)
    report=dict(scene=b.digest,mujoco=mj.__version__,dt=b.dt,rows=rows)
    (b.folder.parent/'M2-03.json').write_text(json.dumps(report,indent=2)+'\n')

