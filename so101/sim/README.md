# SO-101 ｜ 从 PEAR 图 1 到公式（1）

Mac 启动方式见[交接说明](../README.md)。默认先看第 02 页。程序在本机计算，使用独立的仿真模型。姿态与摄像机视角均为仿真设定，不能当作桌上机械臂的标定。

## 论文里谁负责什么

对照 [论文第 3 节](https://arxiv.org/html/2611.18562v2) 和 [作者演示的图 1](https://mit-han-lab.github.io/pear-blog/)。论文中模型读图像、机器人状态和交互历史，输出末端位姿变化量。位置用厘米，旋转用弧度。逆运动学求出关节角，控制器执行，下一轮再观察。训练时模拟器在一整次尝试结束时给出成败。

论文用 RUA 指能使用机器人的智能体。项目采用的 [Hebbian RUA](https://github.com/Hebbian-Robotics/rua) 是一套具体工具，负责把任务编译、检查并根据反馈执行。PEAR 是训练这类智能体的后训练系统。两者研究的问题有交集，不能据此推断 PEAR 训练调用了 Hebbian 服务。

本实验由你给定 ΔY，省去模型推理，只约束工具点的三个位置分量，允许朝向变化。没有训练模型、连接 RUA 服务端或做抓取。

## 01 ｜ 从矩阵的一列讲起

打开 [algorithm.py](algorithm.py) 和 [experiment.py](experiment.py)。代码中的长度用米，页面显示用毫米。

1. `fk(q)` 用五个关节角算夹爪参考点的三维位置，夹爪开度固定。各连杆坐标变换依次相乘，得到末端在世界坐标系中的位姿。MuJoCo 完成了这一步。
2. `finite_difference` 每次只把一个关节向前、向后各转 h 弧度，取两次三维位置之差，除以 2h。每次得到雅可比矩阵 J 的一列。五列并排，得到 3×5 矩阵。脚本把它与引擎算出的 J 逐项对比。
3. `predict` 用一阶泰勒展开 f(q + Δq) ≈ f(q) + JΔq。@ 是矩阵乘法。起点 J 的第 3 行第 3 列约为 −298 mm/rad。只转肘部 +5°，预计高度变化为 −298 × 5π/180 ≈ −26.0 mm。去第 01 页看实际值。把角度翻倍，观察三维预测误差如何变化。被忽略的二阶项随角度平方增长。
4. `solve_step` 反过来求 Δq。J 是长方形矩阵，没有普通逆矩阵。我们最小化 ‖JΔq − e‖² + λ²‖Δq‖²，其中 e 为目标减当前位置。第一项要求接近目标，第二项惩罚过大关节增量。解为 Δq = Jᵀ(JJᵀ + λ²I)⁻¹e。代码先解三元线性方程，再乘 Jᵀ。每走一步重新求 J 和 e。

**动手改一行**。记下默认结果，再把 algorithm.py 的 damping 从 0.015 改为 0.05，重开窗口。记录 +3 cm 要迭代几轮，最终动力学误差是否也明显变化。改完恢复原值。这个局部位置实验未处理避障与抓取姿态。

## 02 ｜ 逆解已经收敛，为什么还差 5.63 mm

点 +3 cm。目标为当前位置加 [0, 0.03, 0] 米。两次回放使用相同关节目标，在 0.6 秒内平滑过渡，再保持 0.6 秒。每 20 ms 更新一次指令，MuJoCo 每 5 ms 积分一次。

本机几何残差为 0.00085 mm。有重力时执行误差 5.626 mm，无重力时为 0.422 mm。几何残差衡量理想关节角对应的位置，执行误差衡量经过物理仿真后达到的位置。重力对这次结果有明显影响，余下误差还可能受摩擦、有限的跟踪增益和保持时间影响。

[trace.jsonl](trace.jsonl) 保存默认 +3 cm 有重力实验的 60 轮输入和反馈。每行的 step.positions 是关节目标，state.positions 是仿真反馈，xyz_m 是工具点在世界中的位置。用最后一行验证下面的结果。

~~~python
import json
from pathlib import Path
import numpy as np

row = json.loads(Path("trace.jsonl").read_text().splitlines()[-1])
dq = np.array(row["state"]["positions"]) - row["step"]["positions"]
print(np.rad2deg(dq))   # 底座、肩、肘、腕俯仰、腕旋转
~~~

肘关节的角度偏差最大，约 +0.547°。要估计五个偏差合起来怎样影响末端，用目标关节角处的 J 乘以弧度制 dq。不要把五个角度直接相加。

## 03 ｜ 手算 PEAR 的一组优势

保持 +3 cm。实验在相同初态下给动作加八种偏移，最后都按距离原目标的误差评分。每条轨迹只拿一次奖励。八个动作由程序事先指定，论文从策略采样多轮轨迹。

将阈值调到 6 mm。只有一条轨迹成功，平均奖励是 1/8。采用总体标准差，标准差为 √7/8。按论文公式（1）计算 Aᵢ = (Rᵢ − 平均奖励)/(标准差 + ε)，成功轨迹约 +2.646，七条失败轨迹各约 −0.378。八个数相加应接近零。

再试 1 mm 和 25 mm。两组成功率分别为 0% 和 100%，但组内每个奖励都等于各自均值，两组优势都为零。论文会替换这种组。放宽门槛只是教学对照，不能算策略进步。论文公式（2）还涉及策略梯度与分数中心化校正，本实验没有更新任何模型权重。

## 复现与来源

- 本机在 work/so101-sim 中使用独立 Python 3.12 环境。迁移时创建虚拟环境，安装 [requirements.txt](requirements.txt)，再运行 `python studio.py`。运行 `python experiment.py` 检查矩阵、误差和奖励，并更新默认轨迹。运行 `python studio.py --test` 测三个页面。
- [模型](https://github.com/Hebbian-Robotics/so101/tree/cebc667f5c8df182d08f248ce0760b8e4e2e71a0/setup/assets/robot/so101) 使用软夹爪与腕部相机版本，保留许可。渲染另加灯光和无碰撞地面。
- [RUA 数据类](https://github.com/Hebbian-Robotics/rua/blob/06f4e4dffef5f2b4dea1606855a1233461351bcf/hebbian_rua/simulator/contract.py) 保存在 rua_contract.py。只在进程内构造 SimStep 和 SimState。efforts 采用执行器力矩绝对值，未复现硬件负载映射、总线延迟和服务端检查。完整连接见 [官方仿真接口](https://github.com/Hebbian-Robotics/rua/blob/main/docs/simulators.md)。
- [PEAR 代码库](https://github.com/mit-han-lab/pear) 列出训练与评测环境，以及 SO-101 部署支持。本地八条轨迹不能充当论文基准复现。
