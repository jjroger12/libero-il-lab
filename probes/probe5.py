"""probe5: 精确加载 pipeline + 四个关键数字 + 手工归一化兜底测试"""
import glob, importlib, json, os, pkgutil
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch

def sec(t):
    print("\n" + "=" * 62 + f"\n== {t}\n" + "=" * 62)

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Harrysunshine--libero-act-sim-goal/snapshots/*/"))[0].rstrip("/")

sec("1. 加载 policy")
from lerobot.policies.act.modeling_act import ACTPolicy
policy = ACTPolicy.from_pretrained(SNAP)
policy.eval()
if torch.cuda.is_available():
    policy.to("cuda")
print("policy 设备:", next(policy.parameters()).device)

sec("2. 精确定位并加载 preprocessor pipeline")
import lerobot.processor as procmod
found = []
for _, name, _ in pkgutil.walk_packages(procmod.__path__, "lerobot.processor."):
    try:
        m = importlib.import_module(name)
    except Exception:
        continue
    for attr in dir(m):
        obj = getattr(m, attr, None)
        if (isinstance(obj, type) and hasattr(obj, "from_pretrained")
                and attr[0].isupper() and obj.__module__ == m.__name__):
            found.append((m.__name__, attr))
print("带 from_pretrained 的类:", found)

Pipeline = None
for mod, attr in found:
    if "pipeline" in mod.lower() or "DataProcessor" in attr:
        Pipeline = getattr(importlib.import_module(mod), attr)
        print("选用:", mod + "." + attr)
        break
if Pipeline is None and found:
    mod, attr = found[0]
    Pipeline = getattr(importlib.import_module(mod), attr)
    print("兜底选用:", mod + "." + attr)
if Pipeline is None:
    raise SystemExit("没找到 Pipeline 类, 把上面 found 列表贴给我")

pre = None
for kwargs in ({"name": "policy_preprocessor"}, {}):
    try:
        pre = Pipeline.from_pretrained(SNAP, **kwargs)
        print("pipeline 加载成功, 参数:", kwargs or "(默认)")
        break
    except TypeError as e:
        print("签名不符", kwargs, ":", e)
    except Exception as e:
        print("加载失败", kwargs, ":", type(e).__name__, e)
if pre is not None:
    print("steps:", [type(s).__name__ for s in getattr(pre, "steps", [])])
else:
    print("!! pipeline 未能加载, 跳过 3~5 节, 直接看第 6 节手工测试")

sec("3. 真实观测")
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

sec("4. 管线路径: 预处理后形态 + 视觉敏感度")
base = None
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

sec("5. 动作 z 分数 (对照训练动作统计量)")
from safetensors.numpy import load_file
st = load_file(os.path.join(SNAP, "policy_preprocessor_step_3_normalizer_processor.safetensors"))
a_mean = np.asarray(st["action.mean"], dtype=float).reshape(-1)
a_std = np.asarray(st["action.std"], dtype=float).reshape(-1)
if base is not None and len(base) == len(a_mean):
    z = (base - a_mean) / np.maximum(a_std, 1e-8)
    print("z 分数:", np.round(z, 2))
    print("|z|>3:", [i for i, z_ in enumerate(z) if abs(z_) > 3] or "无")

sec("6. 兜底: 手工按训练格式构造输入, 直接测策略权重")
official = json.load(open("/tmp/libero_stats.json"))
state_mean = torch.tensor(np.asarray(st["observation.state.mean"], dtype=np.float32).reshape(-1))
state_std = torch.tensor(np.asarray(st["observation.state.std"], dtype=np.float32).reshape(-1))

def manual_prep(b):
    out = {}
    for k, v in b.items():
        if "image" in k:
            x = v.float() / 255.0
            if x.shape[-1] == 3:
                x = x.permute(0, 3, 1, 2)
            m = torch.tensor(np.array(official[k]["mean"], np.float32)).view(1, 3, 1, 1)
            s = torch.tensor(np.array(official[k]["std"], np.float32)).view(1, 3, 1, 1)
            out[k] = ((x - m) / s).to("cuda")
        elif "state" in k:
            out[k] = ((v.float() - state_mean) / state_std).to("cuda")
        else:
            out[k] = v.to("cuda") if torch.is_tensor(v) else v
    return out

def predict_manual(ob):
    try:
        policy.reset()
    except Exception:
        pass
    torch.manual_seed(0)
    with torch.no_grad():
        a = policy.select_action(manual_prep(ob))
    return a.detach().float().cpu().numpy().reshape(-1)

img_keys = [k for k in batch if "image" in k]
m_acts = {}
for name, ob in (("real", batch),
                 ("zeros", {k: (torch.zeros_like(v) if k in img_keys else v) for k, v in batch.items()}),
                 ("noise", {k: (torch.randint(0, 256, tuple(v.shape)).to(v.dtype) if k in img_keys else v)
                            for k, v in batch.items()})):
    try:
        m_acts[name] = predict_manual(ob)
        print(f"[manual-{name}] action[:7] = {np.round(m_acts[name][:7], 4)}")
    except Exception as e:
        print(f"[manual-{name}] 失败: {type(e).__name__}: {e}")
m_base = m_acts.get("real")
if m_base is not None:
    for n, a in m_acts.items():
        if n == "real":
            continue
        d = float(np.abs(a - m_base).max())
        print(f"manual max|real-{n}| = {d:.4f}", "→ 视觉被忽略!" if d < 1e-3 else "→ 视觉有效应")
if m_base is not None and base is not None and len(m_base) == len(base):
    print("max|pipeline - manual| =", round(float(np.abs(base - m_base).max()), 4),
          "(≈0 说明管线做的就是正确的训练格式)")
print("\n完成")
