# 文献初筛 | 2026-12-22
这里区分已核对的设计与待精读问题。尚未逐篇验收，也未完成优先权检索。

## 三种常被混称为 RUA 的接口
- [Skydive 官方说明](https://openai.com/index/meet-skydive/) 与 [Computer use API](https://developers.openai.com/api/docs/guides/tools-computer-use) 的公开入口不同。未核实专用 Skydive API 或官方机器人 SDK。[GripDeck](https://github.com/sfliucug-tech/Skydive-GripDeck) 是第三方模拟臂界面与分支回放案例。可以做交互演示，不能据此宣称真机控制效果。
- [Hebbian RUA](https://github.com/Hebbian-Robotics/rua) 面向 SO-101，任务经类型校验与编译，运行时检查反馈并记录执行轨迹。借鉴任务协议与追踪，实现 PiPER 适配需重新核对动作语义。[RobotUse](https://github.com/robotuse-team/RobotUse) 已探索视觉动作选择和经验复用。
- [PEAR 原文 §3.1–3.3](https://arxiv.org/pdf/2611.18562) 与 [代码](https://github.com/mit-han-lab/pear)。模型读相机帧、机器人状态、历史和指令，输出 JSON 末端变化量，长度用 cm，角度用 rad，外部 IK 和控制器执行。模型承担定位与判断，不能把内置抓取规划的结果等同于这种能力。PEAR 为训练系统，RURL 为交互强化学习方法，仓库实现包含异步采样与 GRPO。作者已公布 Fast 版本和部署条件。27B 全量 BF16 权重按每参数 2 字节约 54 GB，尚未计入训练状态。[官方训练配置](https://github.com/mit-han-lab/pear/blob/main/examples/models/qwen3_8_27b_pear/train/README.md)列出 32 个节点，每节点 8 张 H100 或 4 张 GB300。这是作者实验规模，不代表最低门槛。四张 4090 优先验证小模型交互后训练。

## 第一篇导读和待验收
PEAR 的关键问题是如何让推理模型用环境结果学习连续多轮决策。设历史 h_t 含指令和截至当前的观测，回复 y_t 长 T_t。由条件概率链式法则，整段回复概率是各 token 条件概率的乘积，取对数变为逐项求和。环境执行回复里的动作，下一轮加入新观测。训练要解决整段任务回报如何影响每轮输出。不能把只训练外部分类器称为 RURL。

课堂简化表示为单张 RGB [H,W,3] 和单臂平移 [3]，这不是论文内部张量声明。请解释为什么控制器按米工作时，模型输出 3 cm 不能直接送入，以及为什么只看执行器到位无法确定目标物体已移动。接下来逐项核对附录协议、实际图像与 token 形状、奖励与组内优势、课程采样、LIBERO 扰动、RoboDojo 和 YAM 实机条件、基线数据量与消融，再决定能复现哪一项。

## 最接近的工作
[DTU-Bench](https://arxiv.org/abs/2611.34538) 已比较不同执行阶段和指令更新类型。[SwitchVLA](https://arxiv.org/abs/2506.03574) 已研究执行状态感知切换。[RACER](https://arxiv.org/abs/2409.14674) 已研究语言引导恢复。[上下文恢复系统](https://arxiv.org/abs/2612.06597) 已涉及修复、重规划和终止。重点继续查它们有没有固定相同命令历史、成对改变真实执行结果并显式约束旧目标去向。若已有覆盖，直接复用其协议，研究重观测成本与跨真实控制延迟的稳健性。

## 动作策略与世界模型
[ACT](https://arxiv.org/abs/2304.13705) / [代码](https://github.com/tonyzhaozh/act) 用 CVAE 与动作块，需关注切换时旧动作如何丢弃。[Diffusion Policy](https://arxiv.org/abs/2303.04137) / [代码](https://github.com/real-stanford/diffusion_policy) 条件去噪生成动作序列。两者原版都不能直接当通用语言基线。
[π0](https://arxiv.org/abs/2410.24164) 用流匹配生成动作。[π0.5](https://arxiv.org/abs/2504.16054) 联合语义与动作数据。[π0.7](https://www.physicalintelligence.company/blog/pi07) 关注技能重组。具体开放权重按 [OpenPI](https://github.com/Physical-Intelligence/openpi) 逐项查验。先看 [LeRobot](https://github.com/huggingface/lerobot) 与 [SmolVLA](https://arxiv.org/abs/2506.01844)，工具调用候选为 [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)，尚未测试其定位能力。
[DreamZero](https://arxiv.org/abs/2602.15922) 联合预测未来视觉与动作。后续可问预测残差能否识别滑落，必须先与当前帧检测比较。[Isaac Sim 硬件条件](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)、[源码](https://github.com/isaac-sim/IsaacSim)、[Isaac Lab 文档](https://isaac-sim.github.io/IsaacLab/main/index.html) 和 [源码](https://github.com/isaac-sim/IsaacLab) 留作有并行或视觉需求时的备选。

## 补充核验 · Skydive 与直接 RUA

[OpenAI 产品介绍](https://openai.com/index/meet-skydive/) 描述桌面入口。可编程的第三方路线已找到，[openai-skydive 0.1.2](https://pypi.org/project/openai-skydive/0.1.2/) 提供视频输入和本地动作映射，[SO-101 示例](https://github.com/kevinjosethomas/skydive/blob/main/examples/so101_predefined.py) 用预定义技能操作模拟臂。[RoboParty skydive-RUA](https://github.com/Roboparty/skydive-RUA) 展示异步直接 JSON 动作和模拟器独立计分。[HexaFuture SkyRUA](https://github.com/HexaFuture/SkyRUA) 走浏览器内代码路线。三类实验的接口与归因不同。当前主线用前者接口做离屏技能选择，可替换策略，未确认官方机器人 SDK。下载的第三方 wheel SHA256 与 PyPI 发布页一致，不能据此推断官方背书或服务可用性。
