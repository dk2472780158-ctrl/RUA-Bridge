# RUA-Bridge | 改令时，旧动作到底做到了哪一步？

目标平台为松灵 PiPER 单臂。第一阶段只使用 MuJoCo。当前交付为教学起点，尚无机器人任务成功率。严禁将课堂脚本用于驱动硬件。

在本目录运行，已建好的环境可跳过前两行。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-mac.txt
.venv/bin/python lesson01/check.py
.venv/bin/python lesson01/start.py
```

最后一项在补完循环前会提示待完成。读 [第一课](lesson01/README.md)，然后看 [研究路线](PROJECT_PLAN.md)、[文献与证据](PAPER_NOTES.md) 和 [续课记录](NEXT_SESSION.md)。依赖锁定于 Apple Silicon 测试环境。仓库不含历史资产、设备凭据或训练权重。
