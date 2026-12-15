"""对账: 真实 eval 观测 vs 训练归一化统计量 + 预处理步骤内容"""
import glob, json, os
import numpy as np

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Harrysunshine--libero-act-sim-goal/snapshots/*/"))[0]

print("=== 1. policy_preprocessor.json 内容 (VISUAL 步骤做什么? 有无 Resize?) ===")
pre = json.load(open(os.path.join(SNAP, "policy_preprocessor.json")))
print(json.dumps(pre, indent=2, ensure_ascii=False)[:6000])

print("\n=== 2. 策略期望的输入/输出特征 ===")
cfgj = json.load(open(os.path.join(SNAP, "config.json")))
print("input_features :", json.dumps(cfgj.get("input_features", {}), ensure_ascii=False))
print("output_features:", json.dumps(cfgj.get("output_features", {}), ensure_ascii=False))

print("\n=== 3. 训练归一化统计量 (safetensors) ===")
from safetensors.numpy import load_file
st = load_file(os.path.join(SNAP, "policy_preprocessor_step_3_normalizer_processor.safetensors"))
state_mean = state_std = None
img_stats = {}
for k, v in st.items():
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    print(f"{k}: {np.round(arr, 4)[:12]}")
    if "observation.state" in k and "mean" in k: state_mean = arr
    if "observation.state" in k and "std" in k:  state_std = arr
    if "observation.images" in k:                img_stats[k] = arr

print("\n=== 4. 环境真实观测对账 ===")
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env
cfg = LiberoEnvConfig(task="libero_goal", task_ids=[8])
print("fps:", getattr(cfg, "fps", "?"))
envs = make_env(cfg, n_envs=1)

def find_env(x):
    if hasattr(x, "reset") and hasattr(x, "step"): return x
    if isinstance(x, dict):
        for vv in x.values():
            r = find_env(vv)
            if r is not None: return r
    return None

env = find_env(envs)
try:
    obs, info = env.reset(seed=1000)
except TypeError:
    obs, info = env.reset()

import cv2

print("\n--- 图像数值范围 (关键!) ---")
for k, v in obs.items():
    if "image" not in k: continue
    a = v[0].cpu().numpy() if hasattr(v[0], "cpu") else np.asarray(v[0])
    if a.ndim == 4: a = a[0]
    print(f"{k}: dtype={a.dtype} min={a.min():.3f} max={a.max():.3f}")
    img = a
    if img.dtype != np.uint8 and img.max() <= 1.5: img = img * 255.0
    img = img.astype(np.uint8)
    if img.ndim == 3 and img.shape[2] != 3 and img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))
    f = img.reshape(-1, 3).astype(np.float64)
    print("   逐通道 mean:", np.round(f.mean(0), 2), "(0~255 尺度)")
    fn = "/tmp/evalobs_" + k.replace("/", "_").replace(".", "_") + ".png"
    cv2.imwrite(fn, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

print("\n--- 状态向量 z 分数 ---")
for k, v in obs.items():
    if "state" in k and "image" not in k:
        s = (v[0].cpu().numpy() if hasattr(v[0], "cpu") else np.asarray(v[0])).reshape(-1)
        print(k, "=", np.round(s, 4))
        if state_mean is not None and len(s) == len(state_mean):
            z = (s - state_mean) / np.maximum(state_std, 1e-8)
            print("  训练 mean:", np.round(state_mean, 4))
            print("  训练 std :", np.round(state_std, 4))
            print("  z 分数   :", np.round(z, 2))
            bad = [i for i, zi in enumerate(z) if abs(zi) > 4]
            print("  |z|>4 维度:", bad if bad else "无 — 状态约定与训练一致")

print("\n--- 图像统计量对账 ---")
for k2, arr in img_stats.items():
    print(k2, "=", np.round(arr, 3)[:6])
print("(若训练 mean≈0.4~0.6 而真实图像 mean≈100~150 → 量纲错配实锤)")
print("完成")
