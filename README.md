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
