# libero-il-lab

在单卡 RTX 5080 上独立复现 Diffusion Policy 与 ACT 在 LIBERO benchmark 上的 baseline，再做一轮微调与对比实验，沉淀一份可开源、可被面试官追问的项目作品。

> 纯仿真 + 开源数据集，无真机依赖。

## 项目定位

- **项目名**：libero-il-lab（暂定，可改）
- **周期**：10 周（M0 ~ M4）
- **算力**：RTX 5080 16GB 单卡
- **真机依赖**：无（纯仿真 + 开源数据集）
- **核心交付**：GitHub 仓库 + 评测对比报告 + 演示视频 + 技术笔记
- **简历话术锚点**：“在 LIBERO benchmark 上复现并微调 Diffusion Policy / ACT，达成 XX% 平均成功率”

## 技术栈与依赖

| 模块 | 选型 | 说明 |
| --- | --- | --- |
| 主框架 | LeRobot（huggingface/lerobot） | 数据集、训练、评测一体化，LIBERO 集成最完整 |
| 参考实现 | diffusion_policy_LIBERO（heo0224） | Diffusion Policy 论文 LIBERO 适配版 |
| 底层 | robomimic + MuJoCo | 原版 modular 结构：config / data / training / eval / logging |
| 数据集 | lerobot/libero | 1.9GB（MP4 视频编码），40 任务 / 1693 episodes |
| 实验追踪 | wandb | 训练曲线、超参 sweep、可复现配置 |
| 环境 | Python 3.12+ / PyTorch 2.x / CUDA | Ubuntu 22.04 兼容 |

> 避坑：LIBERO 在 LeRobot 里用 MuJoCo 渲染，训练前必须设置 `MUJOCO_GL=egl` 这类无头渲染后端，否则容易遇到 GUI 上下文崩溃。

## 目录结构

```
libero-il-lab/
├── README.md                       # 项目主页：结果总表 + 演示 GIF + 一键复现命令
├── docs/
│   ├── setup.md                    # 环境搭建、坑点记录（5080/CUDA/egl 渲染）
│   ├── protocol.md                  # LIBERO 评测协议说明（suite / episode / seed）
│   └── notes/                      # 每周踩坑笔记（面试素材）
├── configs/
│   ├── policy/                     # dp_cnn / dp_transformer / act 配置
│   ├── train/                      # 共享训练超参（lr / batch / epochs）
│   └── eval/                        # 4 suite × 10 episodes 评测协议
├── scripts/                        # 下载数据 / 训练 / 评测 / 结果聚合入口
├── src/
│   ├── policies/                   # diffusion.py / act.py
│   ├── envs/                       # libero_wrapper.py
│   └── utils/                      # metrics.py / seeds.py
├── experiments/
│   ├── logs/                       # wandb 离线日志（不入库）
│   ├── checkpoints/                # 模型权重（不入库）
│   └── results/                    # 每次评测输出 JSON
└── notebooks/                      # 数据集可视化 / rollout 渲染
```

## 里程碑

- **M0 · 环境与数据就位（第 1 周）**：LeRobot + LIBERO + MuJoCo 跑通，数据集加载，wandb 项目建好。
- **M1 · Baseline 复现（第 2~3 周）**：Spatial 上复现 DP-CNN 与 ACT baseline，得到对比锚点。
- **M2 · 对比实验与微调（第 4~6 周）**：算法对比、超参 ablation、推理延迟测量。
- **M3 · VLA 延伸（可选，第 7~8 周）**：微调 SmolVLA，做 DP vs ACT vs VLA 三方对比。
- **M4 · 整理输出与开源（第 9~10 周）**：README、结果表、演示视频、技术笔记、简历话术定稿。

## 快速开始

> 环境搭建与一键复现命令待 M0 完成后补充到 `docs/setup.md`。

## 结果总表

> 实验完成后由 `scripts/aggregate_results.py` 自动生成，勿手抄。

| 实验ID | 算法 | 任务套件 | 关键变量 | 成功率 | 推理延迟 | 显存峰值 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dp_cnn_spatial_s42 | Diffusion-CNN | Spatial | 默认 | - | - | - | M1 |
| dp_tr_spatial_s42 | Diffusion-Transformer | Spatial | 换 backbone | - | - | - | |
| act_spatial_s42 | ACT | Spatial | chunk=100 | - | - | - | M1 |
## 环境
- GPU: RTX 5080 16GB (sm_120 / Blackwell)
- Python 3.12 / torch 2.11.0+cu128 / CUDA 12.8
- LeRobot HEAD: 6a0137d2ef9c015466a0330c4df25464b7576a36 (pip install -e ".[libero]")
- MuJoCo 3.8.1, MUJOCO_GL=egl, lerobot-eval/libero CLI verified

## 结果（campaign 79，克隆后可逐字重算）

45 格签名: {(1, (50,), True): 45}

| 对比 | 配对 | b / c | McNemar p | 差(点) | 95% CI |
|---|---|---|---|---|---|
| A(ACT) vs DP | 750 | 39 / 385 | 1.22e-72 | -46.13 | [-58.93, -32.93] |
| A vs n10 | 750 | 123 / 178 | 1.81e-03 | -7.33 | [-19.60, +5.33] |
| n10 vs DP | 750 | 52 / 343 | 1.14e-53 | -38.80 | [-53.73, -22.80] |

按任务分解 n10-A (3seed均值|极差): t0 +30.7 (+26.0~+36.0) | t3 +14.7 (+10.0~+18.0) | t5 -9.3 (-12.0~-6.0) | t6 +30.0 (+12.0~+40.0) | t9 -29.3 (-32.0~-28.0)

一句话: DP > n10 > A; n10 的增益是 task 条件性的 (集级显著、格级 CI 跨零、三赚两赔)。

## 一键复现 (克隆后)
python3 scripts/audit79.py && bash scripts/verdict_79.sh && python3 scripts/pertask79.py && python3 scripts/bootstrap79.py

## 范围
仅 libero_goal 5 task x 3 seed x 50 集, 256x256, batch=1, 这对 checkpoint; 权重不入库 (单文件超 GitHub 100MB 限)。

## 臂定义与 checkpoint 规则

三臂策略层均从零训练 (pretrained_path: null, A/n10 ckpt 内 config 实测; 训练驱动无 init/pretrained 旗标), 视觉骨干 = ImageNet 预训练 ResNet18。
统一预算: 每臂 243,200 样本 — ACT 系 1900 步 × batch 128, DP 3800 步 × batch 64 (1900×128 = 3800×64); save_freq = 步数/4; 一律末步评估。

| 臂 | 是什么 | 与相邻臂的差异 | 评估用 ckpt |
|---|---|---|---|
| A (TAG=a) | ACT 基线: chunk 100 / n_action 100 / lr 1e-5 / 从零, 按 goal 训 8 个 (g11-g16, g18, g19), 战役评 5 个 | — | train_g{goal}_b128/checkpoints/001900 (= 训练终点) |
| n10 (TAG=n10) | ACT 重训对照: 与 A 在全部 8 个 goal 上 train_config 语义全同 — 同超参/预算/seed 1000, 同一份 episodes 清单 (共同源 targets/train_g{goal}.json; 各 goal 33-50 条) | 配置零差异 → A vs n10 = 同配方同种子重训对照 | outputs/variants/n10_{goal}_b128 目录即终态 (无选步动作) |
| DP (TAG=d) | Diffusion Policy (--policy_type diffusion), 按 task 训 10 个, 战役评 5 个; lr 见其 ckpt 内 train_config.json | 策略族 + batch 摊法 (b64, 3800 步, 同预算) | dp_task{t}_b64/checkpoints/003800 (= 训练终点) |

ckpt 选择规则: 固定预算末步评估, 无验证集挑选 — 步号冻结进 run_batch79.sh (DPSTEP 空值保险丝)。
评估映射: task→goal = G {0:g19, 3:g12, 5:g15, 6:g13, 9:g11}; 每对比 750 配对 = 5 task × 3 seed × 50 集。
命名注: "n10" 为标签 — goal 级清单实测 33-50 条 (g11 实测 36 条), 命名数值 ≠ episode 数; 操作定义以各目录内 train_config.json 为准。

