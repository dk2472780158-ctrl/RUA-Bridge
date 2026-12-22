# 源码阅读 | MuJoCo 4.2.0
Python 包和运行时均报告 4.2.0。以下为本课实际核对的同版本路径，等学生复述。

1. [functions.cc L165–180](https://github.com/google-deepmind/mujoco/blob/4.2.0/python/mujoco/functions.cc#L165-L180) 暴露 mj_step，循环内第 171 行调用 ::mj_step。mj_forward 单独绑定。
2. [engine_step.c L105–135](https://github.com/google-deepmind/mujoco/blob/4.2.0/src/engine/engine_step.c#L105-L135) 检查状态，第 114 行算正向动力学，第 125 行本课进入 Euler。
3. [engine_forward.c L2737–2792](https://github.com/google-deepmind/mujoco/blob/4.2.0/src/engine/engine_forward.c#L2737-L2792) mj_forward → mj_forwardSkip，先位置和速度，再控制回调、驱动、加速度与约束。ctrl 到 qacc 不等于时间已经推进。[mj_Euler L2284](https://github.com/google-deepmind/mujoco/blob/4.2.0/src/engine/engine_forward.c#L2284) 负责积分入口。
4. [engine_step.c L157–220](https://github.com/google-deepmind/mujoco/blob/4.2.0/src/engine/engine_step.c#L157-L220) 分步时可在位置速度计算后、驱动计算前填控制量。本版本 step2 不走 RK4 分支。对照[官方仿真说明](https://mujoco.readthedocs.io/en/stable/programming/simulation.html)。

下一轮由学生跟踪第一个非零力矩。Hebbian、PEAR、OpenPI 只完成仓库入口核查，后续分别追任务校验、轨迹评分、动作反归一化。
