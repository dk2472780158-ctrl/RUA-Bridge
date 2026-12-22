# SO-101 双机实验台

Windows 保留两台外接相机，Mac 本地接从臂 USB。Windows 已部署 mac-link/DualFrames.exe 和 HANDOFF-MAC.md。只在 Mac 发起请求时启动，复用 SSH 22，不开放其他端口。所有程序均无运动接口，禁止从图像误差或机械范围推断真机已可执行。

## 直接双击
- **双相机预览.command** 只接视频，默认 5 分钟。关窗停止接收，Windows 在管道关闭后退出，最迟到本次限时。画面时间是 Mac 收到帧后的间隔。预览不存视频。
- **只读采样.command** 请先关预览，确认同一台从臂、供电与现场条件不变、无其他控制程序。请求 Windows 采集 6 秒，在两路时间相近时通过 Mac 只读型号和位置。保存一对图像、六轴原始数值和两端时戳到 field/mac-sessions 下新的目录。核查 RUA 图像结构与软件范围。异常时停止，保留报错。
- **仿真实验.command** 本机 MuJoCo 教学界面，无需硬件。继承 Windows 的五关节位置 IK 与夹爪模型，模拟参数未经现场对齐。另可在本目录运行 ../.venv/bin/mjpython sim/reach.py，按 1 到红块上方、2 改变方块位置、3 复位。只测试到达，不做抓取。

## 数据含义与限制
- 查看 field/so101-calibration-v1.json 和 field/m1-observations。扫限位汇总 2849 帧，六轴范围与标定表一致，zero_ticks 为 null。中心值不能代替模型零位。ID 3 现场读数 3213 高于 soft_max 3158。未见真实 m1-pick-place-waypoints.json。先核对零位、方向、坐标系和软限位，不得放宽限位或复用旧运动指令。
- 两台电脑时钟有偏差。只在同一时钟内比较时间。配对使用 Windows 取帧时差 ≤150 ms 和 Mac 收帧时差 ≤250 ms，取符合条件中 Windows 时间差最小的一组，依次读取关节。取帧时间是软件时间，不可视作曝光时间。只用于静态观测，不用于实时伺服。
- 设备识别和固定主机密钥在 field/，不含私钥。断线先核对同一局域网、Windows IP、Mac en0、控制板序列号和相机租用情况。禁止跳过 SSH 主机身份检查。Windows 端只认原两台外设的名称与 USB 型号，机位变更后需人工核对。
- Windows 的相机程序由原 Capture.cs 改写，源文件见 bridge。若重建，保留相同目录，使用本机允许的 C# 编译方式和 Build.ps1 中列出的引用。未设置常驻服务。Python 3.12 依赖见 requirements-mac.txt，Node 环境按 pnpm-lock.yaml 安装。原 Windows 仿真依赖为 3.17，Mac 使用 MuJoCo 4.2.0。可运行 ../.venv/bin/python sim/experiment.py 与 ../.venv/bin/python sim/reach.py --test 做离线测试。
- node verify.mjs 只检查旧 Windows 样本。node bridge/validate.mjs 检查 Mac 采样。../.venv/bin/python bridge/audit.py 核对标定汇总。现场文件和许可尚未明确的软夹爪网格只留本地，禁止直接公开。

## 关节方向实验
打开 [关节方向实验](关节方向实验.html) 看同一仿真起点的两种方向假设。复算命令为 ../.venv/bin/python sim/compare_mapping.py，使用已保存的初次只读快照。全程无需串口或网络。

## M2-01 · 离线入盒判分
打开[交互式入盒判定实验](入盒判定实验.html)，选择七种初始条件并调整稳定阈值。运行 ../.venv/bin/python sim/tray_report.py 可重新生成。此判分器只用于仿真评估，不向智能体返回物体真值。

## M2-02 · 跟着搭一套 MuJoCo 场景
双击 [开始搭建.command](开始搭建.command)。不启用相机、网络或串口。起点是一台已有的 SO-101 模型。右侧逐关编辑桌面、红块、Python 循环、蓝绿块、白盒，再做红转蓝或红转绿的成对实验。用 ⌘↵ 运行，拖动左侧画面调整视角，双击复位。错误时改好再运行。提示按思路、语法两级提供，仍卡住时把报错交给私教。恢复模板只还原当前关，修改前序关会要求重新验证，后续草稿保留。

草稿在“我的实验”目录自动保存，单独运行 XML 片段或 Python 片段没有上下文。通过场景检查后会导出完整 MJCF 到同一目录，引用本机模型网格。练习只解析受限的循环、赋值和 XML，不能运行任意 Python。关掉窗口后从上次打开的关卡恢复。实验日志 trials.jsonl 记录目标、改令时刻、是否取消旧动作、旧令持续时间、J1 速度峰值和末端水平误差。对照时两行必须使用相同目标和相同切换时刻。

改令对照使用现有 IK 和位置插值。选择 False 会继续旧轨迹至 1.50 秒，True 切换时用当前关节角重建轨迹起点。方块位置为仿真已知值，未加入视觉策略、速度连续规划或抓取。速度峰值取整段仿真中底座速度绝对值的最大值。轨迹颜色显示驱动目标，不表示真实机械臂已经到位。
