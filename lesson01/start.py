from pathlib import Path
import mujoco as mj

m = mj.MjModel.from_xml_path(str(Path(__file__).with_name("arm.xml")))
d = mj.MjData(m)
mj.mj_forward(m, d)
print("nq nv nu", m.nq, m.nv, m.nu)
print("initial xyz (m)", d.site("tip").xpos)

# 你写：重复 250 次。每次给电机 +0.03 N·m，再推进一步。
# 在这里写循环，保留下方检查。

mj.mj_forward(m, d)
print("t, q, v", d.time, d.qpos[0], d.qvel[0])
print("final xyz (m)", d.site("tip").xpos)
if abs(d.time - 0.5) > 1e-9:
    raise SystemExit("待完成：检查步数和时间步长。")
if not (0.295 < d.qpos[0] < 0.300 and 0.99 < d.qvel[0] < 1.02):
    raise SystemExit("检查控制量、写入顺序和单位。")
print("通过数值检查。请继续做反向力矩实验。")
