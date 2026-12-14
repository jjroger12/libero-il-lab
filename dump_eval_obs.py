"""Dump eval observations (v3) - 递归解包嵌套 dict, 直到找到真正的 env"""
import glob, json, os, re
import numpy as np
import cv2

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Harrysunshine--libero-act-sim-goal/snapshots/*/"))[0]

from lerobot.envs.configs import LiberoEnvConfig
cfg = LiberoEnvConfig(task="libero_goal", task_ids=[8])
print("control_mode:", getattr(cfg, "control_mode", "?"))
print("init_states: ", getattr(cfg, "init_states", "?"))

from lerobot.envs.factory import make_env
envs = make_env(cfg, n_envs=1)

def show_tree(x, prefix="", depth=0):
    if depth > 5:
        return
    if isinstance(x, dict):
        for k, v in x.items():
            print(f"{prefix}{k}: {type(v).__name__}")
            show_tree(v, prefix + "  ", depth + 1)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x[:3]):
            print(f"{prefix}[{i}]: {type(v).__name__}")
            show_tree(v, prefix + "  ", depth + 1)
    else:
        has = "有" if hasattr(x, "reset") else "无"
        print(f"{prefix}(叶子) {type(x).__name__}, reset={has}")

print("\n=== make_env 返回结构树 ===")
show_tree(envs)

def find_env(x):
    """深度优先找一个带 .reset 且带 .step 的对象"""
    if hasattr(x, "reset") and hasattr(x, "step"):
        return x
    if isinstance(x, dict):
        for v in x.values():
            r = find_env(v)
            if r is not None:
                return r
    if isinstance(x, (list, tuple)):
        for v in x:
            r = find_env(v)
            if r is not None:
                return r
    return None

env = find_env(envs)
if env is None:
    raise SystemExit("没找到带 .reset/.step 的对象, 请把上面的结构树整段贴给我")
print("\n已定位环境:", type(env))
spec = getattr(env, "spec", None)
print("max_episode_steps:", getattr(spec, "max_episode_steps", None))

try:
    out = env.reset(seed=1000)
except TypeError:
    out = env.reset()
if isinstance(out, tuple) and len(out) == 2:
    obs, info = out
else:
    obs = out

print("reset 成功")

def to_array(v):
    if hasattr(v, "detach"):
        return v.detach().cpu().float().numpy()
    return np.asarray(v, dtype=np.float32)

def to_uint8_hwc(a):
    if a.ndim == 4:
        a = a[0]
    if a.max() <= 1.5:
        a = a * 255.0
    a = a.astype(np.uint8)
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[2] != 3:
        a = np.transpose(a, (1, 2, 0))
    return a

print("\n=== obs keys ===")
state_vec = None
for k, v in obs.items():
    print(f"{k}: shape={getattr(v, 'shape', None)}")
    if "image" in str(k).lower() and hasattr(v, "shape"):
        img = to_uint8_hwc(to_array(v))
        fn = "/tmp/evalobs_" + str(k).replace("/", "_").replace(".", "_") + ".png"
        cv2.imwrite(fn, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print("   已保存:", fn, "| 分辨率:", img.shape[1], "x", img.shape[0])
    elif hasattr(v, "shape"):
        arr = to_array(v).reshape(-1)
        print("   数值:", np.round(arr, 4))
        if "state" in str(k):
            state_vec = arr

print("\n=== policy_preprocessor 步骤与统计量 ===")
try:
    pre = json.load(open(os.path.join(SNAP, "policy_preprocessor.json")))
    txt = json.dumps(pre, ensure_ascii=False)
    for m in sorted(set(re.findall(r'"(?:cls|class|type)"\s*:\s*"([^"]+)"', txt))):
        print("  step:", m)

    def find_state_stats(obj, path=""):
        out = []
        if isinstance(obj, dict):
            for k2, v2 in obj.items():
                p = f"{path}/{k2}"
                if "observation.state" in str(k2) and isinstance(v2, dict) and "mean" in v2:
                    out.append((p, v2["mean"], v2.get("std")))
                out += find_state_stats(v2, p)
        elif isinstance(obj, list):
            for i, v2 in enumerate(obj):
                out += find_state_stats(v2, f"{path}[{i}]")
        return out

    for p, mean, std in find_state_stats(pre):
        mean = np.array(mean, dtype=float)
        print("位置:", p)
        print("  训练集 mean:", np.round(mean, 4))
        if std is not None:
            std = np.array(std, dtype=float)
            print("  训练集 std :", np.round(std, 4))
        if state_vec is not None and len(mean) == len(state_vec):
            z = (state_vec - mean) / np.maximum(std, 1e-8) if std is not None else None
            if z is not None:
                print("  当前 eval 观测 z 分数:", np.round(z, 2))
except Exception as e:
    print("读取 preprocessor 失败:", e)

print("\n完成。")
