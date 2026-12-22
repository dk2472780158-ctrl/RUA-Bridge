"""RGB-only localization at recovery. Separate MuJoCo calibration and held-out shots."""
from pathlib import Path
import json
import sys
import numpy as np
from slip import Slip, Front, TOPS, mj, center, relocate, run

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'bridge'))
from spatial_fit import plane_fit, project


def calibrate(b,renderer):
    # Simulator calibration fixture only. No evaluation episode state is read here.
    cam=Slip(b,renderer,'active')
    addr=b.m.jnt_qposadr[b.m.body('red_block').jntadr[0]]
    def fixture(dx,dy):
        d=b.reset()
        d.qpos[addr:addr+2]+=np.array([dx,dy])/1000
        mj.mj_forward(b.m,d)
        pixel=center(cam.image(d))
        if pixel is None:
            raise ValueError('红块标定点不可见')
        return [*pixel,dx,dy]
    return plane_fit([fixture(x,y) for x in (-15,10,35) for y in (-25,0,25)],
                     [fixture(x,y) for x in (0,22,30) for y in (-12,12)])


class Planar(Slip):
    correction=None
    def recovery_plan(self,b,p,close):
        xy=project(self.H,[p])[0]
        if not (-15<=xy[0]<=35 and abs(xy[1])<=25):
            raise ValueError('目标超出标定区域')
        self.correction=xy.tolist()
        return relocate(b,xy[0]/1000,close,dy=xy[1]/1000)


class PlanarX(Planar):
    """Same planar estimator, with the y adjustment removed."""
    def recovery_plan(self,b,p,close):
        super().recovery_plan(b,p,close)
        self.correction[1]=0.
        return relocate(b,self.correction[0]/1000,close)


def pair(b,renderer,h,goal,offset,delay,case='slip',fault='delay',*,replay=False):
    prefix=None
    rows=[]
    for cls in ((Slip,Planar) if replay else (Slip,PlanarX,Planar)):
        handler=cls(b,renderer,'active',case=='slip',fault,delay)
        handler.H=h
        try:
            r,frames=run(b,goal,offset_mm=offset,interrupt=handler)
        finally:
            handler.restore()
        trajectory=np.stack([q for t,phase,q,*_ in frames if t<=4.45+1e-8])
        if prefix is not None and not np.array_equal(prefix,trajectory):
            raise RuntimeError('配对轨迹不同')
        prefix=trajectory
        r.update(method={Slip:'x',PlanarX:'plane_x',Planar:'xy'}[cls],requested=case,
                 correction_mm=getattr(handler,'correction',None))
        rows.append((r,frames) if replay else r)
    return rows


def experiment(b,label,tests):
    with mj.Renderer(b.m,400,600) as renderer:
        cal=calibrate(b,renderer)
        print(label,'check mm',cal['max_check_mm'],flush=True)
        rows=[]
        for params in tests:
            rr=pair(b,renderer,cal['H'],*params)
            rows.extend(rr)
            print(label,params,rr[0]['initial_state'],[r['success'] for r in rr],rr[-1]['correction_mm'],flush=True)
    return dict(label=label,scene=b.digest,calibration=cal,rows=rows)


def main():
    stress=[(goal,(0,y),delay) for y in (-5,0,5) for delay in (.005,.15,.30)
            for goal in ('blue','green')]
    # Same evaluation fixtures as M3-08, plus layout and offsets not used for fitting.
    old=experiment(Front(tops=TOPS),'M3-08',stress)
    layout=json.loads((ROOT/'M4-02-layout.json').read_text())['assumed_scene_mm']
    unseen=[(goal,(x,y),.15,'slip',fault) for x,y in [(-2,4),(2,-4),(0,6),(0,-6)]
            for goal in ('blue','green') for fault in ('delay','none')]
    controls=[(goal,(0,y),.15,case,'occlusion') for goal in ('blue','green')
              for case,y in [('held',0),('empty',35)]]
    shifted=experiment(Front(layout_mm=layout),'M4-02',unseen+controls)
    data=dict(simulation_only=True,real_calibration=False,mujoco=mj.__version__,groups=[old,shifted])
    (ROOT/'M4-09-recovery.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    main()
