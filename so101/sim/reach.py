"""MuJoCo SO-101 reaching demo. No hardware, no server."""
import time
import sys
from queue import SimpleQueue
import numpy as np
import mujoco as mj
import mujoco.viewer
from experiment import Lab, MODEL, Q0, GRIP

RED = np.array([[.26,-.075,.015],[.26,.065,.015]])
HOME = np.r_[Q0, GRIP]


def scene(extra_blocks=()):
    spec = mj.MjSpec.from_file(str(MODEL))
    def box(body, name, xyz, half, color):
        body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX,
                      pos=xyz, size=half, rgba=color)
    world = spec.worldbody
    box(world,'desk',[.19,0,-.021],[.44,.38,.021],[.17,.26,.35,1])
    white = [.96,.96,.94,1]
    tray = world.add_body(name='white_tray',pos=[.25,.206,0])
    box(tray,'floor',[0,0,.003],[.074,.062,.003],white)
    for i in [-1,1]:
        box(tray,'x'+str(i),[i*.071,0,.019],[.003,.062,.019],white)
        box(tray,'y'+str(i),[0,i*.059,.019],[.068,.003,.019],white)
    cube = world.add_body(name='red_block',pos=RED[0])
    cube.add_freejoint()
    box(cube,'red',[0,0,0],[.015]*3,[.94,.025,.025,1])
    for name, pos, color in extra_blocks:
        body = world.add_body(name=name+"_block", pos=pos)
        body.add_freejoint()
        box(body,name,[0,0,0],[.015]*3,color)
    world.add_light(pos=[.45,-.35,.85],dir=[-.25,.35,-1],diffuse=[.68]*3)
    m = spec.compile()
    m.vis.headlight.ambient[:] = .39
    m.vis.headlight.diffuse[:] = .5
    m.site('gripper_frame').rgba[:] = [.05,1,.76,1]
    m.site('gripper_frame').size[0] = .005
    assert m.nq==13+7*len(extra_blocks) and m.nu==6
    return m


class Demo:
    def __init__(self):
        self.lab = Lab()
        self.m = scene()
        self.d = mj.MjData(self.m)
        self.reset()

    def reset(self):
        mj.mj_resetData(self.m,self.d)
        self.d.qpos[:6] = HOME
        self.d.ctrl[:] = HOME
        self.start = self.end = HOME.copy()
        self.since = 0
        self.index = 0
        mj.mj_forward(self.m,self.d)

    def key(self,k):
        if k==49:
            p = self.d.body('red_block').xpos.copy()
            p[2] = .10
            q,_ = self.lab.ik(p)
            self.start = self.d.ctrl.copy()
            self.end = np.r_[q,GRIP]
            self.since = self.d.time
        elif k==50:
            # Change the initial condition for the block, not an arm action.
            self.index = 1-self.index
            self.d.qpos[6:] = np.r_[RED[self.index],1.,0.,0.,0.]
            self.d.qvel[6:] = 0.
            mj.mj_forward(self.m,self.d)
        elif k==51:
            self.reset()

    def advance(self):
        t = np.clip((self.d.time-self.since)/1.5,0.,1.)
        self.d.ctrl[:] = self.start + (self.end-self.start)*t*t*(3-2*t)
        mj.mj_step(self.m,self.d)

    def gap(self):
        diff = self.d.site('gripper_frame').xpos - self.d.body('red_block').xpos
        return np.linalg.norm(diff[:2])*1000


def camera(cam):
    cam.lookat[:] = [.188,.02,.124]
    cam.azimuth,cam.elevation,cam.distance = 130,-37,.77


def test():
    from PIL import Image
    demo=Demo()
    with mj.Renderer(demo.m,420,620) as r:
        cam=mj.MjvCamera()
        camera(cam)
        for i,k in enumerate([0,49,50,49,51]):
            demo.key(k)
            for _ in range(440):
                demo.advance()
                for c in demo.d.contact:
                    assert set(demo.m.geom(g).name for g in c.geom)=={'desk','red'}
            print(k,demo.gap(),demo.d.site_xpos[0])
            assert (demo.gap()<5 if k==49 else demo.gap()>60)
            r.update_scene(demo.d,camera=cam)
            if i<2:
                dest = MODEL.parents[1] / 'frames'
                dest.mkdir(exist_ok=True)
                Image.fromarray(r.render()).save(dest / f'reach{i}.png')


def main():
    demo=Demo()
    queue=SimpleQueue()
    with mj.viewer.launch_passive(demo.m,demo.d,key_callback=queue.put,
                                  show_left_ui=False,show_right_ui=False) as v:
        with v.lock():
            camera(v.cam)
        while v.is_running():
            start=time.monotonic()
            while not queue.empty():
                demo.key(queue.get())
            for _ in range(4):
                demo.advance()
            v.set_texts((None,None,'1   Reach above red block\n2   Relocate block\n3   Reset\nXY error',
                         f'\n\n\n{demo.gap():.1f} mm'))
            v.sync()
            time.sleep(max(0.,demo.m.opt.timestep*4-(time.monotonic()-start)))


if __name__=='__main__':
    test() if '--test' in sys.argv else main()
