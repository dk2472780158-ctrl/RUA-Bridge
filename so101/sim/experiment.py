"""纯仿真。手工给定位移，求逆运动学，走物理步，再算 PEAR 式 (1)。"""
from pathlib import Path
import json
import numpy as np
import mujoco as mj
from algorithm import predict, solve_step, finite_difference
from rua_contract import SimStep, SimState

HERE = Path(__file__).resolve().parent
MODEL = HERE / 'model/robot-soft-gripper-camera.xml'
Q0 = np.array([0., -.5, .4, .3, 0.])
GRIP = .35
OFFSETS = np.array([-1.5, -1., -.5, 0., .25, .5, 1., 1.5])  # cm
N = 60  # 60 次控制周期，每次 20 ms


def advantages(errors_mm, threshold_mm):
    reward = (np.asarray(errors_mm) <= threshold_mm).astype(float)
    # PEAR 公式 (1)，这里采用总体标准差。
    return reward, (reward - reward.mean()) / (reward.std() + 1e-6)


class Lab:
    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(MODEL))
        self.d = mj.MjData(self.m)
        self.site = self.m.site('gripper_frame').id
        self.m.opt.timestep = .005
        assert self.m.nq == self.m.nv == self.m.nu == 6
        assert [self.m.joint(i).name for i in range(6)] == [
            'shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
        self.p0 = self.fk(Q0)
        self.J = self.jacobian(Q0)

    def fk(self, q):
        # 正运动学。指定五个关节角，求工具点在世界坐标中的位置。
        self.d.qpos[:] = np.r_[q, GRIP]
        mj.mj_forward(self.m, self.d)
        return self.d.site_xpos[self.site].copy()

    def jacobian(self, q):
        self.fk(q)
        J = np.zeros((3, 6))
        mj.mj_jacSite(self.m, self.d, J, None, self.site)
        return J[:, :5]  # 第六轴开合不改变该工具坐标系

    def taylor(self, angle):
        dq = np.zeros(5)
        dq[2] = np.deg2rad(angle)
        estimate = predict(self.p0, self.J, dq)
        actual = self.fk(Q0 + dq)
        return estimate, actual, np.linalg.norm(estimate - actual) * 1000

    def ik(self, target):
        q = Q0.copy()
        trace = []
        for _ in range(30):
            error = target - self.fk(q)
            trace.append(float(np.linalg.norm(error) * 1000))
            if trace[-1] < .01:
                break
            dq = solve_step(self.jacobian(q), error)
            # 限制一次线性化的步长，下轮重新计算 J。
            dq *= min(1., .15 / max(np.linalg.norm(dq), 1e-12))
            q = np.clip(q + dq, *self.m.jnt_range[:5].T)
        if trace[-1] >= .01:
            raise ValueError('目标超出本实验的收敛范围')
        return q, trace

    def run(self, cm, offset=0., gravity=True, record=False):
        # 每条轨迹共享初始状态与评分目标。只改变送入 IK 的候选动作。
        goal = self.p0 + np.array([0., cm/100., 0.])
        proposed = goal + np.array([0., offset/100., 0.])
        qref, ik_trace = self.ik(proposed)
        model = self.m
        data = mj.MjData(model)
        data.qpos[:] = np.r_[Q0, GRIP]
        default = model.opt.gravity.copy()
        if not gravity:
            model.opt.gravity[:] = 0.
        try:
            mj.mj_forward(model, data)
            path, angles, wire = [self.p0.copy()], [data.qpos.copy()], []
            for i in range(1, N + 1):
                t = min(1., i/30.)
                qcmd = Q0 + (qref-Q0) * (3*t*t - 2*t*t*t)
                # 使用 RUA 的消息数据类，在本进程传递，无网络或硬件接口。
                step = SimStep(positions=qcmd.tolist(), gripper_angle=GRIP,
                               powered=True, seconds=.020)
                data.ctrl[:] = [*step.positions, step.gripper_angle]
                mj.mj_step(model, data, nstep=round(step.seconds / model.opt.timestep))
                mj.mj_forward(model, data)
                path.append(data.site_xpos[self.site].copy())
                angles.append(data.qpos.copy())
                if record:
                    state = SimState(positions=data.qpos[:5].tolist(),
                                     velocities=data.qvel[:5].tolist(),
                                     efforts=np.abs(data.actuator_force[:5]).tolist(),
                                     gripper_angle=float(data.qpos[5]))
                    wire.append(dict(t_s=round(data.time, 4), step=step.model_dump(),
                                     state=state.model_dump(), xyz_m=path[-1].tolist()))
        finally:
            model.opt.gravity[:] = default
        errors = np.linalg.norm(np.array(path) - goal, axis=1) * 1000
        return dict(goal=goal, path=np.array(path), q=np.array(angles), ik=ik_trace,
                    errors=errors, wire=wire, qref=qref)

    def group(self, cm):
        return [self.run(cm, x)['errors'][-1] for x in OFFSETS]


def report():
    lab = Lab()
    J_num = finite_difference(lab.fk, Q0)
    diff = np.max(np.abs(lab.J - J_num))
    print('J (mm/rad)\n', np.round(lab.J*1000, 4), '\nJacobian max diff m/rad', diff)
    assert diff < 1e-7
    for a in [1, 2, 5, 10, 20]:
        print('elbow deg, Taylor error mm', a, round(lab.taylor(a)[2], 6))
    for cm in [-6., -3., 3., 6.]:
        run = lab.run(cm, record=True)
        off = lab.run(cm, gravity=False)
        print('cm, IK mm, physics mm, no gravity mm', cm, run['ik'], run['errors'][-1], off['errors'][-1])
        assert len(run['wire']) == N and np.isfinite(run['errors']).all()
        assert run['ik'][-1] < .01
        if cm == 3:
            items = run['wire']
            (HERE/'trace.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in items), encoding='utf-8')
    errs = lab.group(3)
    print('candidate errors mm',np.round(errs,3))
    for threshold in [1, 8, 25]:
        r, A = advantages(errs, threshold)
        assert abs(A.sum()) < 1e-8
        assert (np.ptp(A)>0) == (threshold==8)
        print('threshold mm',threshold, 'R', r, 'A',np.round(A,3))


if __name__ == '__main__':
    report()
