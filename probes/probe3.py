"""probe3: 动态定位 ACTPolicy + 运行时统计量 + 进网络前图像形态 + 视觉敏感度"""
import glob, importlib, json, os, pkgutil
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch

def sec(t):
    print("\n" + "=" * 62 + f"\n== {t}\n" + "=" * 62)

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Harrysunshine--libero-act-sim-goal/snapshots/*/"))[0].rstrip("/")

sec("1. 定位本地 lerobot 与 ACTPolicy")
import lerobot
print("lerobot 包路径:", os.path.dirname(lerobot.__file__))
import lerobot.policies.act as actpkg
print("act 子模块:", [n for _, n, _ in pkgutil.iter_modules(actpkg.__path__)])

ACTPolicy = None
for mod in ("policy", "modeling_act", "modeling_act_policy", "act_policy"):
    try:
        m = importlib.import_module(f"lerobot.policies.act.{mod}")
    except ModuleNotFoundError:
        continue
    if hasattr(m, "ACTPolicy"):
        ACTPolicy = getattr(m, "ACTPolicy")
        print("ACTPolicy 来自:", m.__name__)
        break
if ACTPolicy is None:
    for _, name, _ in pkgutil.walk_packages(actpkg.__path__, actpkg.__name__ + "."):
        m = importlib.import_module(name)
        if hasattr(m, "ACTPolicy"):
            ACTPolicy = getattr(m, "ACTPolicy")
            print("ACTPolicy 来自(遍历):", name)
            break
if ACTPolicy is None:
    raise SystemExit("找不到 ACTPolicy, 把上面子模块列表贴给我")

policy = ACTPolicy.from_pretrained(SNAP)
policy.eval()
print("策略加载成功")

sec("2. 运行时 normalizer 统计量 (注入是否被消费?)")
pre = getattr(policy, "_preprocessor", None) or getattr(policy, "preprocessor", None)
steps = getattr(pre, "steps", None)
for i, s in enumerate(steps or []):
    name = type(s).__name__
    print(f"step[{i}]: {name}")
    if "ormal" in name:
        for attr in ("stats", "_tensor_stats"):
            d = getattr(s, attr, None)
            if d:
                keys = list(d.keys())
                print(f"   {attr}: {len(keys)} 个特征, 含 image 的:",
                      [k for k in keys if "image" in k.lower()] or "无")

sec("3. 真实观测 -> 预处理前后图像形态")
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

sec("4. 视觉敏感度 (固定种子, 消除 VAE 采样随机性)")
use_pre = False
try:
    try:
        policy.reset()
    except Exception:
        pass
    torch.manual_seed(0)
    with torch.no_grad():
        policy.select_action(dict(batch))
except Exception as e:
    use_pre = True
    print("select_action 需要预处理后的输入:", type(e).__name__)

def predict(ob, seed=0):
    try:
        policy.reset()
    except Exception:
        pass
    torch.manual_seed(seed)
    inp = pre(dict(ob)) if use_pre else dict(ob)
    with torch.no_grad():
        a = policy.select_action(inp)
    return a.detach().float().cpu().numpy().reshape(-1)

img_keys = [k for k in batch if "image" in k]
variants = {
    "real": batch,
    "zeros": {k: (torch.zeros_like(v) if k in img_keys else v) for k, v in batch.items()},
    "noise": {k: (torch.randint(0, 256, tuple(v.shape)).to(v.dtype) if k in img_keys else v)
              for k, v in batch.items()},
}
acts = {}
for name, ob in variants.items():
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
        print(f"max|real-{n}| = {d:.4f}", "→ 视觉被忽略!" if d < 1e-3 else "→ 视觉有效应")

sec("5. 策略输出动作 z 分数 (对照训练动作统计量)")
from safetensors.numpy import load_file
st = load_file(os.path.join(SNAP, "policy_preprocessor_step_3_normalizer_processor.safetensors"))
mean = np.asarray(st["action.mean"], dtype=float).reshape(-1)
std = np.asarray(st["action.std"], dtype=float).reshape(-1)
if base is not None and len(base) == len(mean):
    z = (base - mean) / np.maximum(std, 1e-8)
    print("z 分数:", np.round(z, 2))
    print("|z|>3 的维度:", [i for i, z_ in enumerate(z) if abs(z_) > 3] or "无")
print("\n完成")
