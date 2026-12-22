from pathlib import Path
import mujoco as mj

m = mj.MjModel.from_xml_path(str(Path(__file__).with_name("arm.xml")))
d = mj.MjData(m)
mj.mj_forward(m, d)
assert (m.nq, m.nv, m.nu) == (1, 1, 1)
assert d.time == 0
assert abs(d.site("tip").xpos[0] - 0.30) < 1e-10
mj.mj_step(m, d)
assert d.time == m.opt.timestep and d.qvel[0] == 0
print(mj.mj_versionString(), "零输入单步通过", d.time)
