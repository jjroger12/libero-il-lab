"""probe2: 帧数 + 策略配置 + 集长 + 进网络前图像形态 + 视觉敏感度"""
import glob, json, os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np

def sec(t):
    print("\n" + "=" * 62 + f"\n== {t}\n" + "=" * 62)

sec("1. 每集帧数(=策略步数)")
import cv2
for run in ("eval_task8_raw256", "eval_task8_patched"):
    for p in sorted(glob.glob(f"outputs/{run}/videos/libero_goal_8/*.mp4")):
        cap = cv2.VideoCapture(p)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        print(f"{p}: {n} 帧 @ {fps:g}fps ≈ {n/fps if fps else 0:.1f}s")
        cap.release()

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Harrysunshine--libero-act-sim-goal/snapshots/*/"))[0].rstrip("/")

sec("2. 策略配置: chunk_size / n_action_steps")
cfgj = json.load(open(os.path.join(SNAP, "config.json")))
for k in ("chunk_size", "n_action_steps", "n_obs_steps"):
    print(f"{k} = {cfgj.get(k)}")

sec("3. 动作统计量(delta 量级参考)")
from safetensors.numpy import load_file
st = load_file(os.path.join(SNAP, "policy_preprocessor_step_3_normalizer_processor.safetensors"))
for k in sorted(st):
    if "action" in k:
        print(k, "=", np.round(np.asarray(st[k], dtype=float).ravel(), 4))

sec("4. 环境集长上限")
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env
cfg = LiberoEnvConfig(task="libero_goal", task_ids=[8],
                      observation_height=256, observation_width=256, fps=10)
print("cfg.episode_length =", getattr(cfg, "episode_length", "无此字段"))
envs = make_env(cfg, n_envs=1)
def find_env(x):
    if hasattr(x, "reset") and hasattr(x, "step"):
        return x
    if isinstance(x, dict):
        for v in x.values():
            r = find_env(v)
            if r is not None:
                return r
    return None
env = find_env(envs)
print("env 类型:", type(env).__name__)
spec = getattr(env, "spec", None)
if spec is not None:
    print("spec.max_episode_steps =", getattr(spec, "max_episode_steps", None))
for attr in ("max_episode_steps", "_max_episode_steps", "episode_length", "horizon", "_horizon"):
    if hasattr(env, attr):
        print(f"env.{attr} =", getattr(env, attr))
try:
    obs, info = env.reset(seed=1000)
except TypeError:
    obs, info = env.reset()

sec("5. 进网络前的真实图像形态")
import torch
from lerobot.policies.act.policy import ACTPolicy
policy = ACTPolicy.from_pretrained(SNAP)
policy.eval()
pre = getattr(policy, "_preprocessor", None) or getattr(policy, "preprocessor", None)
print("policy 自带 preprocessor:", type(pre).__name__ if pre is not None else "无")
if pre is None:
    from lerobot.processor import DataProcessorPipeline
    pre = DataProcessorPipeline.from_pretrained(SNAP, name="policy_preprocessor")
    print("已显式加载 policy_preprocessor")

def t(v):
    return v if torch.is_tensor(v) else torch.from_numpy(np.asarray(v))

batch = {k: t(v) for k, v in obs.items()}
print("--- 预处理前 ---")
for k, v in batch.items():
    if "image" in k:
        print(f"{k}: {tuple(v.shape)} {v.dtype} min={int(v.min())} max={int(v.max())}")
if pre is not None:
    try:
        out = pre(dict(batch))
        print("--- 预处理后(进网络前) ---")
        for k, v in out.items():
            if "image" in str(k) and torch.is_tensor(v):
                f = v.float()
                print(f"{k}: {tuple(v.shape)} mean={f.mean():.4f} std={f.std():.4f} "
                      f"min={f.min():.4f} max={f.max():.4f}")
    except Exception as e:
        print("pre() 失败:", type(e).__name__, e)

sec("6. 视觉敏感度: real vs zeros vs noise (同一状态,只改图像)")
def predict(ob):
    try:
        policy.reset()
    except Exception:
        pass
    with torch.no_grad():
        try:
            a = policy.select_action(dict(ob))
        except Exception:
            if pre is None:
                raise
            a = policy.select_action(pre(dict(ob)))
        return a.detach().float().cpu().numpy().reshape(-1)

img_keys = [k for k in batch if "image" in k]
v_zero = {k: (torch.zeros_like(v) if k in img_keys else v) for k, v in batch.items()}
v_noise = {k: (torch.randint(0, 256, tuple(v.shape)).to(v.dtype) if k in img_keys else v)
           for k, v in batch.items()}
acts = {}
for name, ob in (("real", batch), ("zeros", v_zero), ("noise", v_noise)):
    try:
        acts[name] = predict(ob)
        print(f"[{name}] action[:7] = {np.round(acts[name][:7], 4)}")
    except Exception as e:
        print(f"[{name}] 失败: {type(e).__name__}: {e}")
base = acts.get("real")
if base is not None:
    for n, a in acts.items():
        if n == "real":
            continue
        d = float(np.abs(a - base).max())
        print(f"max|real - {n}| = {d:.4f}", "→ 视觉被忽略!" if d < 1e-3 else "→ 视觉有效应")
print("\n完成")
