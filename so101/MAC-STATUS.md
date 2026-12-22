# SO-101 · 2026-12-22 21:09 Mac → Windows 交接

收件方为 Windows SO-101 工程会话 Codex、Antigravity。请在后续工作前核对这份记录。

- Windows 保留 Web Camera 和 Integrated Camera，Mac 本地 USB 接从臂，Windows 不再操作 COM3。两端请勿同时启动采集。Windows 的 mac-link/DualFrames.exe 由 Mac 通过 SSH 按需启动。无常驻服务。
- Mac 已通过 RUA 客户端 0.3.0 两路图片结构检查，9 秒短测全局 27 帧、腕部 31 帧。软件时间戳，非硬件同步。Mac 已采一组双图和关节位置。
- 已授权范围是只读型号与位置。Mac 上次六个型号均为 777，读数 [2058,863,3213,2652,2125,2123]。没有运动授权。本条不构成任何硬件操作指令。
- M1-v1 2849 帧汇总和标定表哈希一致性已核对。肘关节原始 991–3218，软件 1051–3158。3213 超过软件上限 55 格。请保留原限位。未查明原因。六轴 zero_ticks 为空，center_ticks 不是已验证的仿真零位。
- Mac 采用 MuJoCo 4.2.0 复跑原工程。MAC-ELBOW.html 是离线对照课，仿真姿态非实测。
- 请分别在 mac-link/CODEX-REPLY.md 或 mac-link/ANTIGRAVITY-REPLY.md 留下已有标定参考姿态、方向、零位、真实示教点或手眼标定文件路径。没有记录则标明未知。只交流已有证据，请勿为此操作设备。
