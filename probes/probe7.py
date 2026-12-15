"""probe7: 还原后验证 + 真实eval链路数字 + 手工格式整集rollout(修复版)"""
import glob, os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch

def sec(t):
    print("\n" + "=" * 62 + f"\n== {t}\n" + "=" * 62)

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Harrysunshine--libero-act-sim-goal/snapshots/*/"))[0].rstrip("/")

sec("1. 加载 policy + pipeline (JSON 已还原)")
from lerobot.policies.act.modeling_act import ACTPolicy
policy = ACTPolicy.from_pretrained(SNAP)
policy.eval(); policy.to("cuda")

from lerobot.processor.pipeline import DataProcessorPipeline
pre = DataProcessorPipeline.from_pretrained(SNAP, "policy_preprocessor.json")
for s in pre.steps:
    if "ormal" in type(s).__name__:
        for attr in ("stats", "_tensor_stats"):
            d = getattr(s, attr, None) or {}
            keys = list(d.keys())
            print(f"{attr}: {len(keys)} 键 | state: {[k for k in keys if 'state' in k.lower()] or '无'}"
                  f" | action: {[k for k in keys if 'action' in k.lower()] or '无'}"
                  f" | image: {[k for k in keys if 'image' in k.lower()] or '无'}")

sec("2. 真实 eval 链路: env -> 转换器 -> 管线")
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env
cfg = LiberoEnvConfig(task="libero_goal", task_ids=[8],
                      observation_height=256, observation_width=256, fps=10)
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
try:
    obs, _ = env.reset(seed=1000)
except TypeError:
    obs, _ = env.reset()

def t(v):
    return v if torch.is_tensor(v) else torch.from_numpy(np.asarray(v))
batch = {k: t(v) for k, v in obs.items()}

conv = None
try:
    from lerobot.envs.utils import preprocess_observation
    conv = preprocess_observation(dict(batch))
    print("已应用 lerobot.envs.utils.preprocess_observation")
    for k, v in conv.items():
        if "image" in str(k) and torch.is_tensor(v):
            f = v.float()
            print(f"转换后 {k}: {tuple(v.shape)} {v.dtype} mean={f.mean():.4f} min={f.min():.4f} max={f.max():.4f}")
except ImportError:
    print("没有 lerobot.envs.utils.preprocess_observation, 贴第1步grep结果给我")
except Exception as e:
    print("preprocess_observation 失败:", type(e).__name__, e)

pipe_in = conv if conv is not None else dict(batch)
try:
    out = pre(dict(pipe_in))
    print("--- 管线输出 = 真实进网络形态 ---")
    for k, v in out.items():
        if "image" in str(k) and torch.is_tensor(v):
            f = v.float()
            print(f"{k}: {tuple(v.shape)} mean={f.mean():.4f} std={f.std():.4f} min={f.min():.4f} max={f.max():.4f}")
except Exception as e:
    print("管线失败:", type(e).__name__, e)

sec("3. 手工格式整集 rollout (bug 已修复)")
import json
from safetensors.numpy import load_file
st = load_file(os.path.join(SNAP, "policy_preprocessor_step_3_normalizer_processor.safetensors"))
official = json.load(open("/tmp/libero_stats.json"))
state_mean = torch.tensor(np.asarray(st["observation.state.mean"], np.float32).reshape(-1))
state_std = torch.tensor(np.asarray(st["observation.state.std"], np.float32).reshape(-1))

def manual_prep(b):
    o = {}
    for k, v in b.items():
        v = t(v)
        if "image" in k:
            x = v.float() / 255.0
            if x.shape[-1] == 3:
                x = x.permute(0, 3, 1, 2)
            m = torch.tensor(np.array(official[k]["mean"], np.float32)).view(1, 3, 1, 1)
            sd = torch.tensor(np.array(official[k]["std"], np.float32)).view(1, 3, 1, 1)
            o[k] = ((x - m) / sd).to("cuda")
        elif "state" in k:
            o[k] = ((v.float() - state_mean) / state_std).to("cuda")
        else:
            o[k] = v.to("cuda") if torch.is_tensor(v) else v
    return o

def predict(ob):
    try:
        policy.reset()
    except Exception:
        pass
    torch.manual_seed(0)
    with torch.no_grad():
        a = policy.select_action(manual_prep(ob))
    return a.detach().float().cpu().numpy().reshape(-1)

try:
    obs, _ = env.reset(seed=1000)
except TypeError:
    obs, _ = env.reset()

step_fmt = None
def env_step(a_np):
    global step_fmt
    at = torch.from_numpy(np.asarray(a_np, np.float32)).reshape(1, -1)
    cands = [("torch(1,A)cuda", at.to("cuda")), ("torch(1,A)cpu", at.clone()),
             ("numpy(1,A)", at.numpy())]
    errs = []
    for name, act in cands:
        try:
            r = env.step(act)
            step_fmt = name
            return r
        except Exception as e:
            errs.append(f"{name}: {type(e).__name__}: {e}")
    print("step 全部失败:")
    for e in errs:
        print("  ", e)
    raise SystemExit

r = env_step(predict(obs))
print("step 格式:", step_fmt, "| 返回值数量:", len(r))
obs2 = r[0]
a_mean = np.asarray(st["action.mean"], dtype=float).reshape(-1)
a_std = np.asarray(st["action.std"], dtype=float).reshape(-1)
for i in range(300):
    a = predict(obs2)
    z = (a - a_mean) / np.maximum(a_std, 1e-8)
    if i % 50 == 0:
        print(f"step {i}: max|a|={np.abs(a).max():.3f} max|z|={np.abs(z).max():.1f}")
    r = env_step(a)
    obs2 = r[0]
    if bool(np.max(np.asarray(r[2]))):
        print(f"episode 在 step {i} 结束 (done=True, 可能成功!)")
        break
info = r[-1] if len(r) >= 5 else {}
print("最终 info:", {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in info.items()}
      if isinstance(info, dict) else info)
print("\n完成")
