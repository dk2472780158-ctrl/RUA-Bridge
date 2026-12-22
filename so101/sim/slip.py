"""Sim-only interruption after physical slip. Camera scale is local to this view."""
from recovery import Interrupt,Front,TOPS,mj,waypoints,run,np,json
from pick import pose

def center(rgb):
    r,g,b=rgb.transpose(2,0,1)
    y,x=np.nonzero((r>100)&(g<60)&(b<60))
    if len(x)<100: return None
    return np.array([x.mean(),y.mean()])

def relocate(b,dx,close,roll=-np.pi/2,dy=0):
    x,y=b.pos['red'][:2]
    def at(x,z,grip,offset=0):
        return pose(b.m,x,y+offset,z,grip,tilt=.12,roll=roll)
    return [('调腕',1.1,at(x+dx,.072,.63,dy)),('重抓下降',.85,at(x+dx,.022,.63,dy)),
            ('贴近',.25,at(x+dx,.022,.63,dy)),('重抓',.65,at(x+dx,.022,close,dy)),
            ('提起',.75,at(x+dx,.060,close,dy)),('移回',.6,at(x,.060,close)),
            ('放回',.75,at(x,.022,close)),('解夹',.55,at(x,.022,.63)),
            ('撤离',.85,at(x,.072,.63))]

class Slip(Interrupt):
    def __init__(self,b,renderer,mode,slip=True,fault='none',delay=.15):
        super().__init__(b,renderer,mode,fault)
        self.inject=slip
        self.delay=delay
        self.b=b
        self.original={j:(b.m.geom(j).priority.copy(),b.m.geom(j).friction.copy()) for j in self.fingers}
        self.lifted=False
        self.lost=False
        self.release=False
        self.self_hit=False
        self.arm={i for i,j in enumerate(b.m.geom_bodyid) if b.m.body(j).name not in
                  ('world','white_tray','red_block','blue_block','green_block')}
        self.recovery_contact=False
        self.recovered_support=False

    def restore(self):
        for j,(priority,friction) in self.original.items():
            self.b.m.geom(j).priority[:]=priority
            self.b.m.geom(j).friction[:]=friction

    def observe(self,d,name):
        super().observe(d,name)
        i=round(d.time/self.dt)
        if self.switch and any(c.efc_address>=0 and set(c.geom)<=self.arm for c in d.contact):
            self.self_hit=True
        if i==820:
            self.stale=(self.image(d),float(d.qpos[5]),float(d.time))
            touch=set()
            for c in d.contact:
                if c.efc_address>=0 and self.red in c.geom: touch.update(c.geom.tolist())
            self.lifted=self.fingers<=touch and d.geom('red').xpos[2]>.045
            if self.inject:
                for j in self.fingers:
                    self.b.m.geom(j).priority[0]=2
                    self.b.m.geom(j).friction[0]=.005
        if i==844: self.restore()
        if 820<i<=890 and self.lifted:
            if any(c.efc_address>=0 and set(c.geom)=={self.desk,self.red} for c in d.contact): self.lost=True
        if self.switch and not self.recovered_support:
            touch=set()
            for c in d.contact:
                if c.efc_address>=0 and self.red in c.geom: touch.update(c.geom.tolist())
            z=d.geom('red').xpos[2]
            if name in ('提起','移回') and self.fingers<=touch and z>.045:
                self.release=True
                self.recovery_contact=True
            if self.recovery_contact and self.desk in touch: self.recovered_support=True
            if self.recovery_contact and not (touch & self.fingers) and z>.030:
                self.high_release=True

    def decide(self,b,goal,close):
        self.switch=round(self.last.time,3)
        self.truth='slip' if self.lost else self.label
        self.first=(self.image(self.last),float(self.last.qpos[5]),float(self.last.time))
        if self.fault=='delay': self.first=self.stale
        if self.fault=='occlusion':
            self.first[0][120:285,235:385]=0
        self.wait=self.mode=='always' or (self.mode in ('active','old_wrist') and
                    (self.switch-self.first[2]>.15 or center(self.first[0]) is None))
        hold=waypoints(b,'red',close)[7][2]
        return [('复查',self.delay+(.2 if self.wait else 0),hold)]

    def resume(self,b,goal,close):
        rgb,self.jaw=(self.image(self.last),float(self.last.qpos[5])) if self.wait else self.first[:2]
        p=center(rgb)
        self.dx,self.dy=(0.,None) if p is None else center(self.before)-p
        self.put_back=self.jaw>.37 or self.dy is None or self.dy>10
        self.regrasp=self.dx>12 and not self.put_back
        self.action='regrasp' if self.regrasp else 'place_back' if self.put_back else 'redirect'
        plan=[]
        if self.regrasp:
            plan=self.recovery_plan(b,p,close)
        elif self.put_back:
            red=waypoints(b,'red',close)
            plan=[('放回',.8,red[4][2]),('放稳',.25,red[4][2]),('解夹',.45,red[2][2]),('撤离',.85,red[0][2])]
        return plan+waypoints(b,goal,close)

    def recovery_plan(self,b,p,close):
        return relocate(b,min(.032,self.dx*.0012),close,roll=np.pi/2 if self.mode=='old_wrist' else -np.pi/2)

    def score(self,r):
        super().score(r)
        if self.self_hit or (self.lost and not self.release): r['success']=False
        r.update(self_contact=self.self_hit,frame_age_s=round(self.switch-self.first[2],3),initial_state=self.truth,decision=self.action,reobserved=bool(self.wait),
                 x_shift_px=round(float(self.dx),2),execution_delay_s=self.delay,
                 recovery_lifted=self.release,pre_switch_drop=self.lost,
                 no_drop_success=bool(r['success'] and not self.lost))

def episode(b,renderer,mode,case,goal,fault,delay=.15,y=None):
    if y is None: y=35 if case=='empty' else 0
    h=Slip(b,renderer,mode,case=='slip',fault,delay)
    try:
        r,f=run(b,goal,offset_mm=(0,y),interrupt=h)
    finally:
        h.restore()
    if h.truth!=case: raise ValueError(f'扰动未复现 {case} / {h.truth}')
    return r,f

if __name__=='__main__':
    b=Front(tops=TOPS)
    rows=[]
    with mj.Renderer(b.m,400,600) as renderer:
        for case in ('held','empty','slip'):
            for goal in ('blue','green'):
                prefix=None
                for fault in ('none','occlusion','delay'):
                    for mode in ('reuse','always','active'):
                        r,f=episode(b,renderer,mode,case,goal,fault)
                        p=np.stack([x[2] for x in f[:890]])
                        if prefix is None: prefix=p
                        assert np.array_equal(prefix,p)
                        rows.append(r)
        wrist=[]
        for y in (-5,0,5):
            for goal in ('blue','green'):
                r,_=episode(b,renderer,'old_wrist','slip',goal,'delay',.15,y)
                wrist.append(r)
        stress=[]
        for y in (-5,0,5):
            for delay in (.005,.15,.30):
                for goal in ('blue','green'):
                    r,_=episode(b,renderer,'active','slip',goal,'delay',delay,y)
                    stress.append(r)
    for mode in ('reuse','always','active'):
        rr=[r for r in rows if r['policy']==mode]
        print(mode,sum(r['success'] for r in rr),len(rr),sum(r['reobserved'] for r in rr),sum(r['no_drop_success'] for r in rr))
    print('stress',sum(r['success'] for r in stress),len(stress))
    (b.folder.parent/'M3-08-slip.json').write_text(json.dumps(dict(scene=b.digest,rows=rows,stress=stress,old_wrist=wrist),indent=2)+'\n')
