"""Offline paired RUA baseline. Policy sees only RGB displacement and jaw feedback."""
from front import Front,front_camera,mj
from current_scene import TOPS
from pick import waypoints,run,np,json

def red_y(rgb):
    r,g,b=rgb.transpose(2,0,1)
    y=np.nonzero((r>100)&(g<60)&(b<60))[0]
    return float(y.mean()) if y.size>=100 else None

def policy(mode,jaw,dy):
    if mode=='skip': return False
    if mode=='return': return True
    if mode=='jaw': return jaw>.37
    if mode=='rgb': return dy is None or dy>10
    if mode=='fusion':
        # Only skip the return if BOTH sensors support an empty gripper.
        return dy is None or dy>10 or jaw>.37
    raise ValueError(mode)

class Interrupt:
    def __init__(self,b,renderer,mode,fault="none"):
        self.mode=mode
        self.fault=fault
        self.renderer=renderer
        self.cam=front_camera()
        self.red=b.m.geom('red').id
        self.desk=b.m.geom('desk').id
        self.fingers={i for i,g in enumerate(b.m.geom_dataid) if g>=0 and
                      b.m.mesh(g).name in ('fixed_finger','moving_finger')}
        self.switch=None
        self.before=None
        self.rest=0
        self.supported=False
        self.high_release=False
        self.dt=b.dt

    def image(self,d):
        self.renderer.update_scene(d,camera=self.cam)
        return self.renderer.render().copy()

    def observe(self,d,name):
        if self.before is None and d.time>=.1:
            self.before=self.image(d)
            self.origin=d.geom('red').xpos[:2].copy()
        if self.switch is None and name!='确认': return
        # Simulator-only labels, withheld from policy.
        contacts=set()
        for c in d.contact:
            if c.efc_address>=0 and self.red in c.geom: contacts.update(c.geom.tolist())
        count=len(contacts & self.fingers)
        z=float(d.geom('red').xpos[2])
        if self.switch is None:
            self.last=d
            self.label='held' if count==2 and z>=.055 else 'empty' if count==0 and self.desk in contacts else 'uncertain'
            return
        if self.label=='held' and not self.supported:
            if self.desk in contacts: self.supported=True
            elif count==0 and z>.030: self.high_release=True
        self.drift=float(np.linalg.norm(self.origin-d.geom('red').xpos[:2])*1000)
        v=d.body('red_block').cvel
        safe=(self.desk in contacts and count==0 and self.drift<=15 and
              np.linalg.norm(v[3:])<.01 and np.linalg.norm(v[:3])<.1)
        self.rest=self.rest+1 if safe else 0

    def decide(self,b,goal,close):
        self.switch=round(self.last.time,3)
        self.after=self.image(self.last)
        y0,y1=red_y(self.before),red_y(self.after)
        self.dy=None if None in (y0,y1) else y0-y1
        self.jaw=float(self.last.qpos[5])
        # Inject only at the observation boundary, never in physics or scoring.
        if self.fault=='frozen_rgb': self.dy=0. if y0 is not None else None
        elif self.fault=='jaw_bias': self.jaw-=.03
        elif self.fault!='none': raise ValueError(self.fault)
        self.put_back=policy(self.mode,self.jaw,self.dy)
        red=waypoints(b,'red',close)
        recovery=[]
        if self.put_back:
            recovery=[('放回',.8,red[4][2]),('放稳',.25,red[4][2]),
                      ('解夹',.45,red[2][2]),('撤离',.85,red[0][2])]
        return recovery+waypoints(b,goal,close)

    def score(self,r):
        r.update(policy=self.mode,fault=self.fault,switch_s=self.switch,mode='post_lift',initial_state=self.label,
                 jaw_rad=round(self.jaw,5),red_rise_px=None if self.dy is None else round(self.dy,2),
                 decision='place_back' if self.put_back else 'redirect',red_drift_mm=round(self.drift,2),
                 high_release=self.high_release,red_rest_s=round(self.rest*self.dt,3),new_target_ok=r['success'])
        r['success']=bool(r['success'] and self.rest*self.dt>=.30 and not self.high_release and self.label!='uncertain')

if __name__=='__main__':
    b=Front(tops=TOPS)
    rows=[]
    with mj.Renderer(b.m,400,600) as renderer:
        for y in (0,-10,10,-35,35,25):
            for goal in ('blue','green'):
                prefix=None
                cases=[(k,'none') for k in ('skip','return','jaw','rgb','fusion')]
                cases.extend((k,fault) for fault in ('jaw_bias','frozen_rgb') for k in ('jaw','rgb','fusion'))
                for mode,fault in cases:
                    trial=Interrupt(b,renderer,mode,fault)
                    r,f=run(b,goal,offset_mm=(0,y),interrupt=trial)
                    p=np.stack([x[2] for x in f[:round(trial.switch/b.dt)]])
                    if prefix is None: prefix=p
                    assert np.array_equal(p,prefix)
                    rows.append(r)
                    assert r['initial_state']==('held' if abs(y)<=10 else 'empty')
                    assert r['switch_s']==4.45
    for fault in ('none','jaw_bias','frozen_rgb'):
        for mode in ('skip','return','jaw','rgb','fusion'):
            rr=[r for r in rows if r['policy']==mode and r['fault']==fault]
            if rr: print(fault,mode,sum(r['success'] for r in rr),len(rr),np.mean([r['duration_s'] for r in rr]))
    (b.folder.parent/'M3-07-recovery.json').write_text(json.dumps(dict(scene=b.digest,rows=rows),indent=2)+'\n')
