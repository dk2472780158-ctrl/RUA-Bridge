import numpy as np
import mujoco as mj
from PIL import Image
from experiment import MODEL


class View:
    def __init__(self):
        spec = mj.MjSpec.from_file(str(MODEL))
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[1, 1, .05],
                                pos=[0,0,-.01], rgba=[.18,.26,.32,1],
                                contype=0, conaffinity=0)
        spec.worldbody.add_light(pos=[.45,-.35,.8], dir=[-.2,.3,-1],
                                 diffuse=[.72,.72,.72], castshadow=True)
        self.m = spec.compile()
        self.m.vis.headlight.ambient[:] = .43
        self.m.vis.headlight.diffuse[:] = .55
        self.m.vis.rgba.haze[:] = [.075,.13,.18,1.]
        self.d = mj.MjData(self.m)
        self.r = mj.Renderer(self.m, height=390, width=560)
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = [.19, 0., .153]
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 129, -31, .57

    def image(self, q, goal, path):
        self.d.qpos[:] = q
        mj.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, camera=self.cam)
        scene = self.r.scene
        def dot(p, radius, rgba):
            mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                            np.full(3, radius), p, np.eye(3).ravel(), np.array(rgba,dtype=np.float32))
            scene.ngeom += 1
        for p in path:
            dot(p,.0017,[.1,.79,1,1])
        dot(goal,.006,[1,.28,.22,.85])
        dot(self.d.site_xpos[0],.004,[.12,1,.8,1])
        return Image.fromarray(self.r.render())

    def close(self):
        self.r.close()
