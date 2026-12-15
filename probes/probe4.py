"""probe4: 显式加载 pipeline + 补齐 probe3 缺失的全部关键数字"""
import glob, importlib, os, pkgutil
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch

def sec(t):
    print("\n" + "=" * 62 + f"\n== {t}\n" + "=" * 62)

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Harrysunshine--libero-act-sim-goal/snapshots/*/"))[0].rstrip("/")

sec("1. 加载 policy 与 preprocessor pipeline (分离对象, 显式串接)")
from lerobot.policies.act.modeling_act import ACTPolicy
policy = ACTPolicy.from_pretrained(SNAP)
policy.eval()
if torch.cuda.is_available():
    policy.to("cuda")
print("policy 设备:", next(policy.parameters()).device)

Pipeline = None
import lerobot.processor as procmod
print("processor 子模块:", [n for _, n, _ in pkgutil.iter_modules(procmod.__path__)])
for _, name, _ in pkgutil.walk_packages(procmod.__path__, "lerobot.processor."):
    m = importlib.import_module(name)
    for attr in dir(m):
        if "Pipeline" in attr:
            Pipeline = getattr(m, attr)
            print("Pipeline 类:", name + "." + attr)
            break
    if Pipeline is not None:
        break
if Pipeline is None:
    raise SystemExit("找不到 Pipeline 类, 贴上面子模块列表")

pre = None
for args in ((SNAP, "policy_preprocessor"), (SNAP,)):
    try:
        pre = Pipeline.from_pretrained(*args)
        break
    except TypeError as e:
        print("from_pretrained", args[1:], "签名不符:", e)
if pre is None:
    pre = Pipeline.from_pretrained(SNAP, name="policy_preprocessor")
print("pipeline:", type(pre).__name__)

sec("2. 运行时 normalizer 统计量 (注入是否被消费?)")
steps = getattr(pre, "steps", None)
for i, s in enumerate(steps or []):
    print(f"step[{i}]: {type(s).__name__}")
    if "ormal" in type(s).__name__:
        for attr in ("stats", "_tensor_stats"):
            d = getattr(s, attr, None)
            if d:
                keys = list(d.keys())
                imgs = [k for k in keys if "image" in k.lower()]
                print(f"   {attr}: {len(keys)} 个特征, image keys: {imgs or '无'}")
                for k in imgs:
                    st = d[k]
                    if hasattr(st, "mean"):
                        print(f"     {k}.mean = {np.round(st.mean.reshape(-1).cpu().numpy(), 4)}")

sec("3. 预处理前后图像形态")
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

out = pre(dict(batch))
print("--- 预处理后(进网络前) ---")
for k, v in out.items():
    if "image" in str(k) and torch.is_tensor(v):
        f = v.float()
        print(f"{k}: {tuple(v.shape)} {v.dtype} mean={f.mean():.4f} std={f.std():.4f} "
              f"min={f.min():.4f} max={f.max():.4f}")

sec("4. 视觉敏感度 (固定种子)")
def predict(ob):
    try:
        policy.reset()
    except Exception:
        pass
    torch.manual_seed(0)
    with torch.no_grad():
        a = policy.select_action(pre(dict(ob)))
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

sec("5. 动作 z 分数")
from safetensors.numpy import load_file
st = load_file(os.path.join(SNAP, "policy_preprocessor_step_3_normalizer_processor.safetensors"))
mean = np.asarray(st["action.mean"], dtype=float).reshape(-1)
std = np.asarray(st["action.std"], dtype=float).reshape(-1)
if base is not None and len(base) == len(mean):
    z = (base - mean) / np.maximum(std, 1e-8)
    print("z 分数:", np.round(z, 2))
    print("|z|>3:", [i for i, z_ in enumerate(z) if abs(z_) > 3] or "无")
print("\n完成")
