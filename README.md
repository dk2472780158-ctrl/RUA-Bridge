# RUA-Bridge · 机械臂中途改令

**“改抓蓝块。”此刻红块还在夹爪里，机械臂应该先做什么？**

RUA-Bridge 在 SO-101 上把这个问题拆成两层。Qwen3-VL-2B 根据抓取前后的画面和夹爪反馈判断旧任务的状态，选择恢复动作。机器人控制器负责把红块放回原位，再把蓝块送入白盒。

[观看 Demo 1 · 有块安全放回 (2× · 22 秒)](demos/rua_bridge_demo1_red_to_blue_2x.mp4) · [Demo 1 原速 · 41 秒](demos/rua_bridge_demo1_red_to_blue_place_back.mp4) · [观看 Demo 2 · 空抓直接转向 `redirect` (2× · 19 秒)](demos/rua_bridge_demo2_empty_redirect_2x.mp4) · [Demo 1 日志](demos/real-rua-rua-switch-1797970132424974000.json) · [Demo 2 日志](demos/real-rua-rua-switch-1797971206182798000.json) · [实验结果](#results) · [训练目标](#rurl)

| Demo 1 · 有块改令 → 4090 判 `held / place_back` 安全退回再抓蓝（2.5×） | Demo 2 · 空抓改令 → 4090 判 `empty / redirect` 跳过回放直抓蓝（2.5×） |
|:---:|:---:|
| ![Demo 1: held -> place_back](demos/rua_bridge_demo1_place_back.gif) | ![Demo 2: empty -> redirect](demos/rua_bridge_demo2_redirect.gif) |

## 真机演示与工程实现

同一次无手扶抓放的两版 1080p 视频，来自 135 帧固定相机记录。下表按原速版标时。演示采用 `rua-switch`，在抬起红块后触发预设改令。另有 `rua-interactive` 支持按键切换目标。

| 时间 | 可核对的行为 |
|---|---|
| 00:10 | 抬起红块。夹爪位置反馈为 2401 ticks。 |
| 00:12 | 改抓蓝块。RTX 4090 返回 `held / false / place_back`，本次服务端耗时 **1,557 ms**。 |
| 00:14–00:19 | 降回红块原位，松爪，撤离。 |
| 00:24–00:34 | 抓蓝块，抬升至盒口期间夹爪维持 2408 ticks，随后松爪至 2816 ticks。 |
| 00:36 起 | 归位。日志共 17 个动作段，结束时六轴力矩使能读数均为 0。 |

### 双层架构

```mermaid
flowchart TB
    subgraph P["策略层 · RTX 4090"]
        V["Qwen3-VL-2B + LoRA"] --> D{"是否重观测"}
        D -->|否| A["状态估计与恢复动作"]
    end
    subgraph E["执行层 · SO-101"]
        C["固定相机与关节反馈"] --> W["三色质心定位与路点修正"]
        W --> M["本地技能调度与关节插值"]
        M --> R["SO-101 抓放与归位"]
        R --> C
    end
    C -->|前后帧、帧龄、夹爪读数、新目标| V
    D -->|是，最多一次| C
    A -->|结构化 JSON| M
    B["MuJoCo 配对场景与反事实奖励"] -.->|离线 SFT 与 RURL| V
```

- **视觉定位**　真机控制器（`so101/bridge/real_rua_pick.py`） 在抓取前用 600×400 固定视角提取红、蓝、绿质心，按像素偏移修正底座、肩、肘的悬停、抓取和抬升路点。该修正发生在动作开始前，依赖相机位置和示教布局，未检测到颜色时沿用名义路点。
- **改令决策**　客户端（`rua_train/policy_client.py`） 计算红块位移与可见面积，推理服务（`rua_train/serve_policy.py`） 在改令时接收双帧和遥测。`reobserve=true` 时再采一次。模型只返回决策，约 25 Hz 的关节插值在本地执行。1,557 ms 是单次请求的服务端耗时。
- **执行边界**　`held → place_back` 放回红块，`empty → redirect` 转向新目标。仿真还支持 `slip → regrasp`。当前真机端将 `regrasp` 和格式无效的输出转入放回流程，滑落后重新定位抓取仍待验证。红、蓝、绿各有真机执行记录，公开演示覆盖红转蓝一例，尚无三色统计成功率。

<a id="results"></a>
## MuJoCo 基准与消融

**294 个场景，2,940 次 episode。** 采集器（`rua_bench/collect.py`） 在每个场景运行 4 条规则策略，并枚举是否重观测与 3 种恢复动作的 6 个组合。规则策略之间逐项比对改令前的关节位置序列。学习策略可按决策查表评分，复用同一批物理结果。

| 划分（`rua_bench/splits.py`） | 场景 | Episodes | 布局 |
|---|---:|---:|---|
| 训练 | 180 | 1,800 | `tops_nominal`、`m4_02_shifted` |
| 开发 | 54 | 540 | 同布局，保留不同的偏移与故障组合 |
| 测试 | 60 | 600 | 未见布局 `axis_170_heldout` |

观测覆盖夹持、空抓、滑落，以及正常、三档延迟、完全与部分遮挡、正负夹爪偏置、冻结帧和延迟叠加偏置。联合成功要求新目标入盒、红块稳定至少 0.30 秒，并通过高处释放、自碰撞和丢失检查。任务奖励（`rua_bench/env.py`） 为成功得 1 分，重观测扣 0.15，高处释放扣 0.50，自碰撞扣 0.25，超过 8.5 秒的部分每秒扣 0.02。

**主要发现**

1. 始终重观测达到 60/60，但平均奖励 0.7120。主动规则仅在 40% 的场景重观测，奖励 0.7431。配对差值的 95% bootstrap 区间为 [−0.0320, 0.0834]，仍包含零。
2. MLP 的 Extra-SFT 成功率最高，GRPO 平均奖励最高。两个指标对应不同的部署取舍。
3. 初版 State-CoT SFT + RURL 在留出集 `axis_170_heldout` 通过 52/60（86.67%，奖励 0.7256），8 次失败中 6 次源于未触发主动重观测、2 次源于冻帧跨模态冲突。针对性加入难例/重观测过采样与物理一致状态边际塑形后，升级版 **State-CoT SFT + RURL v2 (`qwen3vl_statecot_rurl_v2_strong`)** 在开发集达到 **51/54（94.44%，奖励 0.7958）**，在未见留出集直接冲到 **57/60（95.00%，Wilson 95% 区间 86.30%–98.29%）**、滑落恢复 **17/20**、主动重观测降至 **16.67%**（远低于主动规则的 40% 与始终重观测的 100%）、高处释放 **0.00%**、JSON 合规 **100.00%**、平均奖励 **0.7943**——在未见布局上同时超越所有人工规则基线（主动规则 93.33% / 0.7431，始终重观测 0.7120），逼近使用精确状态特征的 5-seed MLP+GRPO（0.8071）。

### 留出集全表

成功率、重观测率和 JSON 合规率按百分比列出。滑落列为恢复数 / 滑落数。MLP 汇总 5 个种子（11、23、37、51、71）在相同 60 个场景上的结果。Oracle 事后选取最高奖励分支，仅作参照。横线表示报告未提供或不适用。

| 方法 | 成功数 | 成功率 % | 滑落 | 重观测 % | 平均奖励 | JSON % |
|---|---:|---:|---:|---:|---:|---:|
| 规则 · 直接切换 | 20/60 | 33.33 | 0/20 | 0.00 | 0.0907 | — |
| 规则 · 复用观测 | 52/60 | 86.67 | 12/20 | 0.00 | 0.7418 | — |
| 规则 · 始终重观测 | 60/60 | 100.00 | 20/20 | 100.00 | 0.7120 | — |
| 规则 · 主动重观测 | 56/60 | 93.33 | 16/20 | 40.00 | 0.7431 | — |
| Oracle | 60/60 | 100.00 | 20/20 | 10.00 | 0.8506 | — |
| MLP · SFT | 283/300 | 94.33 | 86/100 | 12.00 | 0.7923 | — |
| MLP · Extra-SFT | 287/300 | 95.67 | 92/100 | 11.67 | 0.7997 | — |
| MLP · SFT + GRPO | 286/300 | 95.33 | 87/100 | 10.33 | 0.8071 | — |
| VLM · Frozen | 40/60 | 66.67 | 20/20 | 100.00 | 0.1430 | 100.00 |
| VLM · Balanced SFT | 51/60 | 85.00 | 14/20 | 6.67 | 0.6921 | 100.00 |
| VLM · Balanced SFT + GRPO | 50/60 | 83.33 | 14/20 | 0.00 | 0.6803 | 100.00 |
| VLM · Zero-SFT GRPO¹ | 40/60 | 66.67 | 20/20 | 100.00 | 0.1430 | 100.00 |
| VLM · Zero-SFT RB-GRPO | 40/60 | 66.67 | 0/20 | 100.00 | 0.4210 | 0.00 |
| VLM · Zero-SFT RB-GRPO v2 | 40/60 | 66.67 | 0/20 | 100.00 | 0.3897 | 0.00 |
| VLM · SFT + RB-GRPO v2 | 50/60 | 83.33 | 14/20 | 53.33 | 0.5981 | 56.67 |
| VLM · Clean SFT | 30/60 | 50.00 | 8/20 | 0.00 | 0.2104 | 100.00 |
| VLM · Zero-SFT RURL | 28/60 | 46.67 | 0/20 | 0.00 | 0.2844 | 100.00 |
| VLM · Clean SFT + RURL | 31/60 | 51.67 | 6/20 | 0.00 | 0.2634 | 100.00 |
| VLM · State-CoT SFT + RURL (v1) | 52/60 | 86.67 | 14/20 | 0.00 | 0.7256 | 100.00 |
| VLM · State-CoT SFT + RURL (v2) | 54/60 | 90.00 | 14/20 | 26.67 | 0.7306 | 100.00 |
| VLM · **State-CoT SFT + RURL (v2-strong, 已部署)** | **57/60** | **95.00** | **17/20** | **16.67** | **0.7943** | **100.00** |
| 约束评测 · Frozen | 40/60 | 66.67 | 20/20 | 100.00 | 0.1430 | — |
| 约束评测 · LoRA SFT | 52/60 | 86.67 | 14/20 | 0.00 | 0.7271 | — |
| 约束评测 · Extra-SFT | 52/60 | 86.67 | 14/20 | 0.00 | 0.7248 | — |
| 约束评测 · SFT + RB-GRPO | 50/60 | 83.33 | 14/20 | 0.00 | 0.6803 | — |
| 约束评测 · Zero-SFT RB-GRPO | 40/60 | 66.67 | 0/20 | 66.67 | 0.4410 | — |

¹ 沿用报告名。训练脚本无论是否从基座初始化都会写入 `sft_ckpt`，该报告未单列 `from_base`。约束评测单独列出。格式无效时评测器可能采用回退动作，因此任务得分可以非零。不同初始化、输出模板和解码方式之间的差值不能单独归因于 RURL。

数据来源 · [规则与 Oracle](rua_bench/data/test_baseline_summary.json) · [MLP 五种子](rua_train/policy_mlp/outputs/mlp_sft_grpo_report.json) · [VLM 全部报告](rua_train/vlm_grpo/outputs/) · [部署模型 v2-strong](rua_train/vlm_grpo/outputs/qwen3vl_statecot_rurl_v2_strong_report.json)

<a id="rurl"></a>
## 后训练 · 有限动作集上的变分 RURL

[Balanced SFT + GRPO](rua_train/vlm_grpo/outputs/vlm_grpo_report.json) 的 180 个采样组中，只有 16 组出现非零奖励方差。恢复决策空间很小，可以直接枚举并利用所有候选的物理反馈。

**1. 枚举候选。** 第一阶段将 `reobserve` 的两个取值与三个动作组合，得到 6 个 JSON 候选。第二阶段只比较 3 个动作。State-CoT 版本按动作附加对应状态标签。第一阶段选择重观测时，训练代码沿用第二阶段最优奖励，候选动作与最优动作一致加 0.04，否则减 0.02。这项塑形只用于训练。

**2. 构造奖励目标。** 给定观测 $x$ 和候选奖励 $R_k$，最大化期望奖励与熵的加权和，得到唯一的 Boltzmann 分布。温度 $\tau>0$ 控制对最优动作的集中程度。

$$
q_\tau=\underset{q\in\Delta_K}{\arg\max}\left[\sum_k q_kR_k+\tau H(q)\right],
\qquad q_\tau(k)=\frac{\exp(R_k/\tau)}{\sum_j\exp(R_j/\tau)}.
$$

**3. 拟合候选分布。** 对完整回答逐 token 求和得到 $\ell_k=\log p_\theta(y_k\mid x)$，再在候选之间归一化为 $\pi_\theta=\mathrm{softmax}(\ell)$。令 $k^*=\arg\max_k R_k$，对最优回答附加格式锚定项。

$$
\mathcal L=D_{\mathrm{KL}}(q_\tau\Vert\pi_\theta)-\lambda\ell_{k^*},
\qquad
\frac{\partial\mathcal L}{\partial\ell_k}
=\pi_\theta(k)-q_\tau(k)-\lambda\mathbf 1[k=k^*].
$$

训练实现（`rua_train/vlm_grpo/train_vlm_rurl.py`） 先无梯度计算候选权重，再逐条重算序列分数、反向传播，并按 16 和梯度累积步数缩放。默认 $\tau=0.08$、$\lambda=0.25$。解析梯度对固定候选分数精确成立，精确性限于枚举集合。训练时若两次前向使用不同的 dropout 掩码，实际更新会带有随机误差。

## 复核与复现

只读复核部署得分和演示记录只需 Python 标准库。在仓库根目录执行以下代码，无需连接机器人。

```bash
python3 - <<'PY'
import json
from pathlib import Path
def read(path):
    return json.loads(Path(path).read_text())

counts = [read(f"rua_bench/data/{s}_baseline_summary.json")["n_scenarios"]
          for s in ("train", "dev", "test")]
test = read("rua_train/vlm_grpo/outputs/qwen3vl_statecot_sft_rurl_report.json")["test_heldout"]
demo = read("demos/real-rua-rua-switch-1797970132424974000.json")
assert counts == [180, 54, 60] and (test["success_count"], test["n"]) == (52, 60)
assert demo["rua_decision"]["action"] == "place_back" and demo["torque_after"] == [0]*6
print(sum(counts)*10, test["success_rate"], demo["rua_decision"]["latency_ms"])
PY
```

- **重建基准**　从 采集入口（`rua_bench/collect.py`） 和 训练说明（`rua_train/README.md`） 开始。完整采集需 MuJoCo 场景、网格和渲染环境。五种子复测使用 `--seeds 11 23 37 51 71`。
- **模型服务**　服务端（`rua_train/serve_policy.py`） 默认加载 `outputs_clean/qwen3vl_statecot_sft_rurl`，启动后通过 `/health` 确认实际适配器。缺少适配器目录时服务会加载冻结基座。权重、完整训练集与台架标定需另备。
- **证据链**　视频渲染器（`so101/bridge/render_demo_mp4.py`） 按时间戳编码 H.264，并保留末帧。展示日志仅将三处本机绝对路径改为文件名。演示路点依赖现场布局，不宜跨设备直接复用。

[第一课](lesson01/README.md) · [研究设计](PROJECT_PLAN.md) · [实验记录](EXPERIMENT_LOG.md) · [协作交接](AGENT_SYNC.md)
