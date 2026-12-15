"""probe8: 管线正确键名三角测量 + 动作去归一化 A/B rollout"""
import glob, inspect, json, os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch

def sec(t):
    print("\n" + "=" * 62 + f"\n== {t}\n" + "=" * 62)

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Harrysunshine--libero-act-sim-goal/snapshots/*/"))[0].rstrip("/")

sec("1. policy 处理器属性 + select_action 源码")
from lerobot.policies.act.modeling_act import ACTPolicy
policy = ACTPolicy.from_pretrained(SNAP)
policy.eval(); policy.to("cuda")
proc_attrs = [a for a in dir(policy) if "processor" in a.lower()]
print("policy 上的处理器相关属性:", proc_attrs)
for a in proc_attrs:
    v = getattr(policy, a, None)
    print(f"  policy.{a} =", type(v).__name__ if v is not None else None)
print("--- select_action 源码 (看返回值是否去归一化) ---")
print(inspect.getsource(type(policy).select_action)[:2000])

sec("2. 管线三角测量: 正确键名下, 三种图像形态各会发生什么")
from lerobot.processor.pipeline import DataProcessorPipeline
pre = DataProcessorPipeline.from_pretrained(SNAP, "policy_preprocessor.json")
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env
cfg = LiberoEnvConfig(task="libero_goal", task_ids=[8],
                      observation_height=256, observation_width=256, fps=10)
envs = make_env(cfg, n_envs=1)
def find_env(x):
    if hasattr(x, "reset") and hasattr(x, "step"): return x
    if isinstance(x, dict):
        for v in x.values():
            r = find_env(v)
            if r is not None: return r
    return None
env = find_env(envs)
try: obs, _ = env.reset(seed=1000)
except TypeError: obs, _ = env.reset()
def t(v): return v if torch.is_tensor(v) else torch.from_numpy(np.asarray(v))
batch = {k: t(v) for k, v in obs.items()}

def probe_pipe(tag, b):
    try:
        out = pre(dict(b))
        for k, v in out.items():
            if "image" in str(k) and torch.is_tensor(v):
                f = v.float()
                print(f"[{tag}] {k}: {tuple(v.shape)} mean={f.mean():.2f} std={f.std():.2f} min={f.min():.2f} max={f.max():.2f}")
    except Exception as e:
        print(f"[{tag}] 崩溃: {type(e).__name__}: {str(e)[:150]}")

# 形态1: HWC float 0~255 (probe7 实测的转换器输出, 键名正确)
b1 = {k: (t(v).float() if "image" in k else t(v)) for k, v in obs.items()}
probe_pipe("HWC_0-255", b1)
# 形态2: CHW float 0~255 (若隐藏环节只 permute 不 /255)
b2 = {k: (t(v).float().permute(0, 3, 1, 2) if "image" in k else t(v)) for k, v in obs.items()}
probe_pipe("CHW_0-255", b2)
# 形态3: CHW float 0~1 (正确训练格式)
b3 = {k: (t(v).float().permute(0, 3, 1, 2) / 255.0 if "image" in k else t(v)) for k, v in obs.items()}
probe_pipe("CHW_0-1", b3)

sec("3. 动作 A/B rollout: 原样 vs 去归一化")
from safetensors.numpy import load_file
st = load_file(os.path.join(SNAP, "policy_preprocessor_step_3_normalizer_processor.safetensors"))
official = json.load(open("/tmp/libero_stats.json"))
state_mean = torch.tensor(np.asarray(st["observation.state.mean"], np.float32).reshape(-1))
state_std = torch.tensor(np.asarray(st["observation.state.std"], np.float32).reshape(-1))
a_mean = np.asarray(st["action.mean"], dtype=np.float32).reshape(-1)
a_std = np.asarray(st["action.std"], dtype=np.float32).reshape(-1)

def manual_prep(b):
    o = {}
    for k, v in b.items():
        v = t(v)
        if "image" in k:
            x = v.float() / 255.0
            if x.shape[-1] == 3: x = x.permute(0, 3, 1, 2)
            m = torch.tensor(np.array(official[k]["mean"], np.float32)).view(1, 3, 1, 1)
            sd = torch.tensor(np.array(official[k]["std"], np.float32)).view(1, 3, 1, 1)
            o[k] = ((x - m) / sd).to("cuda")
        elif "state" in k:
            o[k] = ((v.float() - state_mean) / state_std).to("cuda")
        else:
            o[k] = v.to("cuda") if torch.is_tensor(v) else v
    return o

def predict(ob):
    try: policy.reset()
    except Exception: pass
    torch.manual_seed(0)
    with torch.no_grad():
        a = policy.select_action(manual_prep(ob))
    return a.detach().float().cpu().numpy().reshape(-1)

def rollout(denorm, tag, max_steps=300):
    try: o, _ = env.reset(seed=1000)
    except TypeError: o, _ = env.reset()
    succ, done_step = False, None
    for i in range(max_steps):
        a = predict(o)
        if denorm:
            a = a * a_std + a_mean
        r = env.step(torch.from_numpy(np.asarray(a, np.float32)).reshape(1, -1))
        o = r[0]
        if i == 0:
            print(f"[{tag}] step0 动作[:5] = {np.round(a[:5], 3)}")
        if bool(np.max(np.asarray(r[2]))):
            done_step = i
            info = r[-1] if len(r) >= 5 else {}
            succ = bool(np.max(np.asarray(info.get("is_success", [False])))) if isinstance(info, dict) else False
            break
    print(f"[{tag}] done_step={done_step} success={succ}")
    return succ

print("A 组: 动作原样喂 env (probe7 的做法)")
rollout(False, "A-原样")
print("B 组: 先去归一化 a*std+mean 再喂 env")
rollout(True, "B-去归一化")
print("\n完成")
