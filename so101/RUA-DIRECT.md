# RUA 主线与可选 Skydive 策略

任务以 SO-101 MuJoCo 离屏渲染开始。输入为 600 × 400 的 RGB 帧，左上角的色块代表最新指令。控制器先接近红块，在仿真 0.6 秒处切换目标。策略只选技能，已知物体坐标的逆解控制器生成关节轨迹。策略等待期间暂停仿真，不能据此推断连续实时控制能力。已有桌面实验不参与这条链路。

## 本地复现

双击 [RUA离线验证.command](RUA离线验证.command)，或在 so101 运行以下命令。

```sh
../.venv/bin/python sim/rua_direct.py
../.venv/bin/python sim/test_direct.py
```

第一条用色块规则跑一次，写入 我的实验/rua_direct.jsonl。第二条回放离线事件，覆盖两色成功、错误目标、提前停止、乱序和重复指令。仿真帧和控制分离，动作协议为 R 接近红块、B/G 重新指定目标、D 下降、C 闭爪、L 抬升、T 转运、O 松开。事件名 computer.press 用于传递离散动作，不注入键盘，不捕获屏幕。技能内部有完整物理步进，阶段之间按顺序接受动作。改令时检验 0.6 秒处关节和物体位置与确定性重放一致。分数同时要求目标匹配和物理通过。

## 可选在线实验

[第三方客户端](https://pypi.org/project/openai-skydive/0.1.2/)使用非官方 WebRTC 接口。参考 [SO-101 示例](https://github.com/kevinjosethomas/skydive/blob/main/examples/so101_predefined.py) 和 [接口文档](https://github.com/kevinjosethomas/skydive/blob/main/docs/API.md)。此路径可能因账号权限或服务协议变化而失效。独立环境安装 requirements-skydive.txt，另需本项目 Python 依赖。先运行 sim/check_skydive_transport.py 测试客户端的 VideoInput 和 ActionSpace，不登录、不建立远程会话。

在线模式必须显式运行 sim/rua_direct.py --online-skydive。第三方客户端会使用自己的本地登录状态，缺失时可能发起浏览器登录并保存令牌。确认信任该客户端、接受认证和传输后再使用。只发送离屏仿真画面和任务文本，不传实拍帧或麦克风音频。执行有 90 秒超时，最多处理 24 个已映射事件。需结合会话是否成功、动作日志和物理结果判断，不能把安装、离线通过或启动尝试计为远程成功。

## 研究边界

最新实拍帧只用于人工标注三个方块顶面，按边长约 40 mm 重建相对分布。底座朝向、红块基准和盒位置仍为假设。远程模型不参与角点拟合。固定阶段的技能选择是一条工程基线，尚未覆盖自由动作、夹持中改令、主动重观测与滑落后恢复。后续以同观测、同执行器、同评分比较替换策略后的结果。
