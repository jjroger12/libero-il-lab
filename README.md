# libero-il-lab

> **用 LeRobot 在 LIBERO-Goal 上做 Diffusion Policy vs ACT 的受控对比**：预注册协议、3 种子 × 5 任务 × 50 集、750 配对 McNemar 检验，DP 显著优于 ACT（p=1.2e-72）。

| 对比 | 成功率差 | McNemar p |
|---|---|---|
| **DP vs ACT** | **+46.1 pts** | **1.2e-72** |
| DP vs ACT-n10 臂 | +38.8 pts | 1.1e-53 |
| A vs n10（同配方重训，噪声参照） | −7.3 pts（CI 跨零） | 1.8e-03 |

![DP rollout（成功片段，checkpoint 003800）](assets/rollout_dp.gif)

> 差值口径：前者 − 后者；每对比 750 配对 = 5 task × 3 seed × 50 集。完整统计（95% CI、按任务分解）见下文「结果」。

## 仓库地图

| 位置 | 职责 |
|---|---|
| `PREREG_campaign79.md` | 预注册宪法：口径/种子/判决规则，先于结果写定 |
| `scripts/run_batch79.sh` | 45 格批量评估入口（DPSTEP 空值保险丝） |
| `scripts/eval_pair79.sh` | 单对比评估（双档 SAME 收据） |
| `scripts/audit79.py` | 账本审计：45 格 {.log,.done} 对齐 + 签名 |
| `scripts/verdict_79.sh` | 三对比 McNemar 判决 |
| `scripts/pertask79.py` · `bootstrap79.py` | 按任务分解（均值/极差）· 差值 95% bootstrap CI |
| `scripts/train_chain_78.sh` · `run_train_arm.py` | 训练链与驱动（ACT 系完整配方见各臂 train_config.json） |
| `outputs/` | 45 格账本 + 各臂 train_config.json 血统件 + 历史日志 |
| `targets/` | goal 靶单 train_g*.json（episodes 清单源头）+ 哨兵 |
| `probes/` | 环境/API 侦察史（probe2–14） |

## 快速开始（复现分层）

- **T1 验证判决（克隆即跑，无需 GPU）**：判决是已入库日志的纯函数——下方「一键复现」逐字重算出本页全部数字。
- **T2 复现评估（需权重 + GPU）**：权重不入库（单文件超 GitHub 100MB 限）；按「环境」搭好后以 `run_batch79.sh` / `eval_pair79.sh` 重评，口径与种子以 PREREG 为准。
- **T3 从零训练（需数据集 + GPU）**：统一预算 243,200 样本/臂；完整训练配方（超参/seed/episodes 清单）逐字存于各臂目录 `train_config.json`，生产者命令可据此重建（A/n10 启动命令未单独归档）；goal 靶单在 `targets/`（选题标准未归档，清单以 train_g*.json 为准）。

## 一键复现（克隆后）

```bash
python3 scripts/audit79.py && bash scripts/verdict_79.sh && python3 scripts/pertask79.py && python3 scripts/bootstrap79.py
```

## 环境

- GPU：RTX 5080 16GB（sm_120 / Blackwell）
- Python 3.12 / torch 2.11.0+cu128 / CUDA 12.8
- LeRobot HEAD：`6a0137d2ef9c015466a0330c4df25464b7576a36`（`pip install -e ".[libero]"`）；依赖锁见 `requirements.txt`
- MuJoCo 3.8.1，`MUJOCO_GL=egl`，lerobot-eval/libero CLI verified

## 结果（campaign 79 — 克隆后可逐字重算）

45 格签名：`{(1, (50,), True): 45}`

| 对比 | 配对 | b / c | McNemar p | 差(点) | 95% CI |
|---|---|---|---|---|---|
| A(ACT) vs DP | 750 | 39 / 385 | 1.22e-72 | -46.13 | [-58.93, -32.93] |
| A vs n10 | 750 | 123 / 178 | 1.81e-03 | -7.33 | [-19.60, +5.33] |
| n10 vs DP | 750 | 52 / 343 | 1.14e-53 | -38.80 | [-53.73, -22.80] |

按任务分解 n10−A（3seed 均值，括号内极差）：t0 +30.7 (+26.0~+36.0) | t3 +14.7 (+10.0~+18.0) | t5 -9.3 (-12.0~-6.0) | t6 +30.0 (+12.0~+40.0) | t9 -29.3 (-32.0~-28.0)

一句话：**DP > n10 > A**；n10−A 差异是 task 条件性的（集级显著、格级 CI 跨零、三赚两赔）——但 A≡n10（同配方同清单同种子，见臂定义），该对比 = 同配方重训噪声参照；真臂差异见 DP 两对比。

## 范围

仅 libero_goal 5 task × 3 seed × 50 集，256×256，batch=1，这对 checkpoint；权重不入库（单文件超 GitHub 100MB 限）。

## 臂定义与 checkpoint 规则

三臂策略层均从零训练（pretrained_path: null，A/n10 ckpt 内 config 实测；训练驱动无 init/pretrained 旗标），视觉骨干 = ImageNet 预训练 ResNet18。

统一预算：每臂 243,200 样本 —— ACT 系 1900 步 × batch 128，DP 3800 步 × batch 64（1900×128 = 3800×64）；save_freq = 步数/4；一律末步评估。

| 臂 | 是什么 | 与相邻臂的差异 | 评估用 ckpt |
|---|---|---|---|
| A (TAG=a) | ACT 基线：chunk 100 / n_action 100 / lr 1e-5 / 从零，按 goal 训 8 个（g11-g16, g18, g19），战役评 5 个 | — | train_g{goal}_b128/checkpoints/001900（= 训练终点） |
| n10 (TAG=n10) | ACT 重训对照：与 A 在全部 8 个 goal 上 train_config 语义全同 —— 同超参/预算/seed 1000，同一份 episodes 清单（共同源 targets/train_g{goal}.json；各 goal 33-50 条） | 配置零差异 → A vs n10 = 同配方同种子重训对照 | outputs/variants/n10_{goal}_b128 目录即终态（无选步动作） |
| DP (TAG=d) | Diffusion Policy（--policy_type diffusion），按 task 训 10 个，战役评 5 个；lr 见其 ckpt 内 train_config.json | 策略族 + batch 摊法（b64，3800 步，同预算） | dp_task{t}_b64/checkpoints/003800（= 训练终点） |

ckpt 选择规则：固定预算末步评估，无验证集挑选 —— 步号冻结进 run_batch79.sh（DPSTEP 空值保险丝）。

评估映射：task→goal = G {0:g19, 3:g12, 5:g15, 6:g13, 9:g11}；每对比 750 配对 = 5 task × 3 seed × 50 集。

命名注："n10" 为标签 —— goal 级清单实测 33-50 条（g11 实测 36 条），命名数值 ≠ episode 数；操作定义以各目录内 train_config.json 为准。

## 技术栈

| 模块 | 选型 | 说明 |
|---|---|---|
| 主框架 | LeRobot (huggingface/lerobot) | 数据集、训练、评测一体化，LIBERO 集成最完整 |
| 参考实现 | diffusion_policy_LIBERO (heo0224) | Diffusion Policy 论文 LIBERO 适配版 |
| 底层 | robomimic + MuJoCo | modular 结构：config / data / training / eval / logging |
| 数据集 | lerobot/libero | 1.9GB（MP4），40 任务 / 1693 episodes |
| 实验追踪 | 日志 + JSON 账本 | outputs/ 内 .log/.done/JSON，判决可离线复算 |

> 避坑：LIBERO 在 LeRobot 里用 MuJoCo 渲染，训练前必须设 `MUJOCO_GL=egl` 无头渲染后端，否则容易 GUI 上下文崩溃。
