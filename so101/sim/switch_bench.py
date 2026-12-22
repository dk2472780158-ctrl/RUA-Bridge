"""Offline M2-02b. Replay the student's scene. No serial or network."""
import json
import hashlib
import numpy as np
import mujoco as mj
from guided_lab import HERE, Lab, Q0, GRIP, check, parse_loop
from pathlib import Path

WORK=HERE.parent/'我的实验'
MODES={'A':'始终去红块','B':'排完旧动作','C':'取消并重排','D':'实测角 + 速度','E':'接续参考 + 速度'}
T=1.5

def boundary(a,b,c):
    # Values of the student's h(u) and h'(u) at its endpoints.
    return a, a+b+c, a+2*b+3*c

def valid(coeff):
    return np.allclose(boundary(*coeff),[1,0,0],rtol=0,atol=1e-8)

class Bench:
    def __init__(self,folder=WORK):
        self.folder=folder
        scene=folder/'场景-05.xml'
        self.digest=hashlib.sha256(scene.read_bytes()).hexdigest()
        self.m=mj.MjModel.from_xml_path(str(scene))
        self.dt=self.m.opt.timestep
        n,self.step=parse_loop((folder/'03_step.py').read_text())
        if self.step!=mj.mj_step or n!=100 or not np.isclose(self.dt,.005):
            raise ValueError('请核对第 03 关的循环和场景时间步。')
        d=self.reset()
        check(self.m,d,5)
        lab=Lab()
        self.pos={}
        self.q={}
        for name in ['red','blue','green']:
            p=d.body(name+'_block').xpos.copy()
            p[2]=.10
            self.pos[name]=p
            self.q[name]=lab.ik(p)[0]

    def reset(self):
        d=mj.MjData(self.m)
        d.qpos[:6]=np.r_[Q0,GRIP]
        d.ctrl[:]=d.qpos[:6]
        mj.mj_forward(self.m,d)
        return d

    def run(self,mode,target,when,coeff=None):
        if mode not in MODES or target not in ('blue','green') or not .2<=when<=2:
            raise ValueError('请选择有效模式、目标和时刻。')
        if mode in 'DE' and (coeff is None or not valid(coeff)):
            raise ValueError('先检查三个边界条件。')
        d=self.reset()
        dt=self.dt
        switch=round(when/dt)
        replace={'A':None,'B':max(switch,round(T/dt)),'C':switch,'D':switch,'E':switch}[mode]
        goal='red' if mode=='A' else target
        end=max(3.4,when+1.9)
        start=Q0.copy()
        velocity=np.zeros(5)
        xyz=[]; q=[]; v=[]; command=[]
        for i in range(round(end/dt)):
            if i==replace:
                start=d.qpos[:5].copy()
                velocity=d.qvel[:5].copy()
                if mode=='E':
                    # Extrapolate the previous analytic reference to the switching instant.
                    w=min(1.,i*dt/T)
                    start=Q0+(self.q['red']-Q0)*w*w*(3-2*w)
            changed=replace is not None and i>=replace
            dest=self.q[goal if changed else 'red']
            u=min(1.,(i-(replace if changed else 0))*dt/T)
            ref=start+(dest-start)*u*u*(3-2*u)
            if changed and mode in 'DE':
                a,b,c=coeff
                ref=ref+T*velocity*(a*u+b*u*u+c*u*u*u)
            if not np.isfinite(ref).all() or np.any(ref<self.m.jnt_range[:5,0]) or np.any(ref>self.m.jnt_range[:5,1]):
                raise ValueError('目标参考量超出模型范围。')
            command.append(ref.copy())
            d.ctrl[:5]=ref
            self.step(self.m,d)
            mj.mj_forward(self.m,d)
            q.append(d.qpos.copy())
            v.append(d.qvel[:5].copy())
            xyz.append(d.site('gripper_frame').xpos.copy())
        xyz,q,v,command=map(np.asarray,(xyz,q,v,command))
        accel=np.diff(v[:,0],prepend=0)/dt
        metrics=dict(mode=mode,target=goal,switch_s=when if replace is not None else None,
            stale_s=None if replace is None else (replace-switch)*dt,
            peak_rad_s=float(np.max(np.abs(v[:,0]))),
            accel100=float(np.max(np.abs(accel[switch:switch+round(.1/dt)]))),
            xy_mm=float(1000*np.linalg.norm(xyz[-1,:2]-self.pos[goal][:2])),
            length_mm=float(1000*np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()),
            ref_jump=float(abs(command[switch,0]-command[switch-1,0])))
        return dict(metrics=metrics,q=q,v=v,cmd=command,xyz=xyz,acc=accel,switch=switch,replace=replace)

    def compare(self,target,when,coeff=None):
        runs={k:self.run(k,target,when,coeff) for k in ('ABC' if coeff is None else 'ABCDE')}
        n=runs['A']['switch']
        for r in runs.values():
            if not np.array_equal(r['q'][:n],runs['A']['q'][:n]):
                raise ValueError('改令前的状态不相同，不能比较。')
        return runs

    def record(self,runs,target,when,coeff):
        line={'scene_sha256':self.digest,'mujoco':mj.__version__,'dt':self.dt,'target':target,
              'switch_s':when,'coefficients':coeff,'results':[r['metrics'] for r in runs.values()]}
        with (self.folder/'07_trials.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(line)+'\n')
