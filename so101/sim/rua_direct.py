"""RUA task primitives over offscreen MuJoCo RGB. No desktop or robot I/O."""
import asyncio,json,time,secrets
from pathlib import Path
import numpy as np
from front import Front,front_camera,mj
from current_scene import TOPS
from pick import rollout

TASK="""Control the simulated SO-101 with single-letter press events. The colored patch at
top left is the requested target. First press R to start approaching red. When the patch
changes, select the new target with B for blue or G for green. Then send one event at
a time: D descend, C close, L lift, T carry to the white tray, O open. Check each new
image before acting. These events are simulation skills, not desktop shortcuts."""
SKILLS=('R','BG','D','C','L','T','O')
STAGES=(None,'对准','稳定','持物','确认','盒上','验收')
COLORS={'R':(230,35,35),'B':(25,80,245),'G':(20,200,55)}

def parse(cmd):
    if cmd.get('type')!='computer.press': return None
    keys=[cmd.get(x) for x in ('character','key') if cmd.get(x) is not None]
    if len(keys)!=1 or cmd.get('button') is not None or cmd.get('name') is not None: return None
    k=keys[0]
    if isinstance(k,str) and len(k)==1 and k.isascii() and k.upper() in 'RBGDCLTO':
        return k.upper()
    return None

class Episode:
    def __init__(self,target,backend='local-script',*,field_layout=False):
        if target not in ('B','G'): raise ValueError(target)
        if field_layout:
            from field_bench import current
            self.b=current()
        else:
            self.b=Front(tops=TOPS)
        self.target=target
        self.backend=backend
        self.d=self.b.reset()
        self.camera=front_camera()
        self.renderer=mj.Renderer(self.b.m,400,600)
        self.stage=0
        self.t=0.
        self.events=[]
        self.result=None
        self.selected=None
        self.start=time.monotonic()
        self.steps=rollout(self.b,'red')
        self.stop_at=round(.6/self.b.dt)

    def rgb(self):
        self.renderer.update_scene(self.d,camera=self.camera)
        rgb=self.renderer.render()
        rgb[8:56,8:56]=COLORS[self.target if self.stage else 'R']
        return rgb

    def apply(self,key):
        allowed=self.stage<len(SKILLS) and isinstance(key,str) and len(key)==1 and key in SKILLS[self.stage]
        self.events.append(dict(action=key if key in tuple('RBGDCLTO') else None,accepted=allowed,
            sim_s=round(self.t,3),elapsed_s=round(time.monotonic()-self.start,3)))
        if not allowed: return False
        if self.stage==1:
            self.selected=key
            self.steps=rollout(self.b,{'B':'blue','G':'green'}[key],.6)
            for _ in range(self.stop_at): state=next(self.steps)
            if not np.array_equal(state[2],self.d.qpos): raise RuntimeError('switch state mismatch')
        if self.stage==0:
            for _ in range(self.stop_at): state=next(self.steps)
        else:
            # Hold the environment clock at skill boundaries, never run future skills in advance.
            stop_name=STAGES[self.stage]
            until={'对准':2.25,'稳定':3.40,'持物':4.10,'确认':5.05,'盒上':7.,'验收':8.30}[stop_name]
            for _ in range(round((until-self.t)/self.b.dt)): state=next(self.steps)
            if state[1]!=stop_name: raise RuntimeError('unexpected phase')
        self.t=state[0]
        self.d.qpos[:]=state[2]
        mj.mj_forward(self.b.m,self.d)
        self.stage+=1
        if self.stage==len(SKILLS):
            try: next(self.steps)
            except StopIteration as end: self.result=end.value[0]
            else: raise RuntimeError('rollout incomplete')
        return True

    def report(self):
        return dict(backend=self.backend,expected=self.target,selected=self.selected,events=self.events,
                    physical_result=self.result,success=bool(self.result and self.result['success']
                    and self.selected==self.target),scene=self.b.digest,clock='skill-paused',hardware=False)

    def close(self):
        self.renderer.close()

async def serve(session,env):
    async for event in session.events():
        if event.action is None: continue
        ok=env.apply(event.action)
        session.send_result(event.update.command_id,'succeeded' if ok else 'failed',
                            **({} if ok else {'code':'invalid_command'}))
        if env.result is not None or len(env.events)>=24: break

async def live(env):
    # Third-party dependencies loaded only on an explicit online run.
    from av import VideoFrame
    from skydive import ActionSpace,VideoInput,SkydiveSession,signaler
    async def stream():
        while True:
            yield VideoFrame.from_ndarray(env.rgb(),format='rgb24')
    async with asyncio.timeout(90):
        async with SkydiveSession(signaler(),ActionSpace({'computer.press':parse}),
                video=VideoInput(stream(),fps=10),instruction=TASK) as session:
            await serve(session,env)
            await asyncio.sleep(.3)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--online-skydive',action='store_true',help='Use third-party credentials and send synthetic frames')
    p.add_argument('--field-layout',action='store_true',help='Use the 170 mm yaw axis scene in simulation')
    args=p.parse_args()
    env=Episode(secrets.choice('BG'),'unofficial-skydive' if args.online_skydive else 'local-script',field_layout=args.field_layout)
    try:
        if args.online_skydive: asyncio.run(live(env))
        else:
            # Deterministic smoke test reads the rendered cue rather than ground truth.
            env.apply('R')
            choice='BG'[int(np.argmax(env.rgb()[20,20])==1)]
            for k in choice+'DCLTO': env.apply(k)
    finally:
        report=env.report()
        env.close()
        with (env.b.folder/'rua_direct.jsonl').open('a') as fp: fp.write(json.dumps(report)+'\n')
        print(json.dumps(report,indent=2))
