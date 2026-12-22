# RUA-Bridge Module 2 — Benchmark & Post-Training (`rua_bench/` + `rua_train/`)

Owner: **Antigravity** (read-only reuse of `so101/sim/`, zero edits to `so101/`).

## Directory Layout
- `rua_bench/`: Portable MuJoCo interruptible-manipulation benchmark (works on macOS + headless Linux EGL on 4×4090).
  - Strict split isolation: `train` / `dev` use `tops_nominal` + `m4_02_shifted`; held-out `test` uses unseen `axis_170_heldout`.
  - Covers `held / empty / slip` × 10 observation fault regimes (`none`, `delay_short/mid/long`, `occlusion`, `partial_occlusion`, `jaw_bias_pos/neg`, `frozen_rgb`, `combo_delay_bias`).
- `rua_train/policy_mlp/`: Fast PyTorch active-reobservation & recovery MLP (SFT vs Extra-SFT vs Interactive GRPO).
- `rua_train/vlm_grpo/`: Multimodal `Qwen3-VL-2B-Instruct` pipeline on RTX 4090 (Frozen Zero-Shot → LoRA SFT → Matched Extra-SFT Control → Interactive GRPO with simulator rewards).

## Quick Commands (on 4×4090)
```bash
export MUJOCO_GL=egl
export HF_ENDPOINT=https://hf-mirror.com

# 1. Collect paired train/dev/test trajectories + RGB frames + rule baselines
python -m rua_bench.collect --splits train dev test --workers 8

# 2. Train & evaluate PyTorch MLP (SFT vs Extra-SFT vs GRPO, 3 seeds)
python -m rua_train.policy_mlp.train_mlp --seeds 11 23 37

# 3. Run Frozen VLM + LoRA SFT + Extra-SFT on 4090 GPU 0
CUDA_VISIBLE_DEVICES=0 python -m rua_train.vlm_grpo.train_vlm_sft

# 4. Run Interactive GRPO post-training from LoRA SFT checkpoint on 4090 GPU 0
CUDA_VISIBLE_DEVICES=0 python -m rua_train.vlm_grpo.train_vlm_grpo
```
