"""probe6: 正确加载 pipeline + 管线/手工双路径对比 + 手工格式整集 rollout"""
import glob, inspect, json, os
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
policy.eval(); policy.to("cuda")
print("policy 设备:", next(policy.parameters()).device)

sec("2. 正确加载 pipeline (补上 config_filename)")
from lerobot.processor.pipeline import DataProcessorPipeline
print("签名:", inspect.signature(DataProcessorPipeline.from_pretrained))
pre = None
for cf in ("policy_preprocessor.json", "policy_preprocessor"):
    try:
        pre = DataProcessorPipeline.from_pretrained(SNAP, cf)
        print("加载成功: config_filename =", cf)
        break
    except Exception as e:
        print(f"config_filename={cf} 失败: {type(e).__name__}: {e}")
if pre is not None:
    print("steps:", [type(s).__name__ for s in getattr(pre, "steps", [])])
    for s in getattr(pre, "steps", []):
        if "ormal" in type(s).__name__:
            for attr in ("stats", "_tensor_stats"):
                d = getattr(s, attr, None)
                if d:
                    keys = list(d.keys())
                    imgs = [k for k in keys if "image" in k.lower()]
                    print(f"normalizer.{attr}: {len(keys)} 键, image 键: {imgs or '无'}")
                    for k in imgs:
                        stt = d[k]
                        if hasattr(stt, "mean"):
                            print("  ", k, "mean =", np.round(stt.mean.reshape(-1).cpu().numpy(), 4))

sec("3. 观测 + 手工训练格式构造")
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

from safetensors.numpy import load_file
st = load_file(os.path.join(SNAP, "policy_preprocessor_step_3_normalizer_processor.safetensors"))
official = json.load(open("/tmp/libero_stats.json"))
state_mean = torch.tensor(np.asarray(st["observation.state.mean"], np.float32).reshape(-1))
state_std = torch.tensor(np.asarray(st["observation.state.std"], np.float32).reshape(-1))

def manual_prep(b):
    out = {}
    for k, v in b.items():
        v = t(v)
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

batch = {k: t(v) for k, v in obs.items()}

sec("4. 管线预处理结果 vs 手工训练格式 (逐键对比)")
man = manual_prep(batch)
if pre is not None:
    try:
        out = pre(dict(batch))
        for k, v in out.items():
            if "image" in str(k) and torch.is_tensor(v):
                f = v.float()
                print(f"管线输出 {k}: {tuple(v.shape)} mean={f.mean():.4f} std={f.std():.4f} "
                      f"min={f.min():.4f} max={f.max():.4f}")
        for k in man:
            if k in out and torch.is_tensor(out[k]):
                a, b = out[k].float().reshape(-1), man[k].float().reshape(-1)
                if a.numel() == b.numel():
                    print(f"max|管线-手工| [{k}] = {(a - b).abs().max().item():.4f}")
                else:
                    print(f"[{k}] 形状不同: 管线{tuple(out[k].shape)} vs 手工{tuple(man[k].shape)}")
    except Exception as e:
        print("pre() 失败:", type(e).__name__, e)
else:
    print("pipeline 未加载, 跳过对比")

sec("5. 双路径动作对比 + 敏感度")
def predict(ob, path):
    try:
        policy.reset()
    except Exception:
        pass
    torch.manual_seed(0)
    with torch.no_grad():
        inp = pre(dict(ob)) if path == "pipe" else manual_prep(ob)
        a = policy.select_action(inp)
    return a.detach().float().cpu().numpy().reshape(-1)

img_keys = [k for k in batch if "image" in k]
variants = {
    "real": batch,
    "zeros": {k: (torch.zeros_like(t(v)) if k in img_keys else v) for k, v in batch.items()},
    "noise": {k: (torch.randint(0, 256, tuple(t(v).shape)).to(t(v).dtype) if k in img_keys else v)
              for k, v in batch.items()},
}
for path in (("pipe", "manual") if pre is not None else ("manual",)):
    acts = {}
    for name, ob in variants.items():
        try:
            acts[name] = predict(ob, path)
            print(f"[{path}-{name}] action[:7] = {np.round(acts[name][:7], 4)}")
        except Exception as e:
            print(f"[{path}-{name}] 失败: {type(e).__name__}: {e}")
    if "real" in acts:
        for n, a in acts.items():
            if n != "real":
                d = float(np.abs(a - acts["real"]).max())
                print(f"{path} max|real-{n}| = {d:.4f}", "→ 视觉被忽略!" if d < 1e-3 else "→ 视觉有效应")
if pre is not None:
    try:
        ap = predict(batch, "pipe"); am = predict(batch, "manual")
        print("max|pipe动作 - manual动作| =", round(float(np.abs(ap - am).max()), 4),
              "(≈0 → 管线做的就是训练格式; 差大 → 管线格式 bug 实锤)")
    except Exception as e:
        print("双路径动作对比失败:", type(e).__name__, e)

sec("6. 手工格式整集 rollout (1 集, 最多 300 步, 与 eval 唯一差别=输入格式)")
try:
    obs, _ = env.reset(seed=1000)
except TypeError:
    obs, _ = env.reset()

a_mean = np.asarray(st["action.mean"], dtype=float).reshape(-1)
a_std = np.asarray(st["action.std"], dtype=float).reshape(-1)

step_fmt = None
def env_step(a):
    global step_fmt
    cands = [("torch(1,A)cuda", a.reshape(1, -1).to("cuda")),
             ("torch(1,A)cpu", a.reshape(1, -1).cpu()),
             ("numpy(1,A)", a.reshape(1, -1).cpu().numpy()),
             ("torch(A,)cpu", a.cpu())]
    order = cands if step_fmt is None else [c for c in cands if c[0] == step_fmt]
    errs = []
    for name, act in order:
        try:
            r = env.step(act)
            step_fmt = name
            return r
        except Exception as e:
            errs.append(f"{name}: {type(e).__name__}: {e}")
    print("step 全部格式失败:")
    for e in errs:
        print("  ", e)
    raise SystemExit

ret = env_step(predict(obs, "manual"))
print("step 格式:", step_fmt, "| 返回值数量:", len(ret))
obs2, reward, done = ret[0], ret[1], ret[2]
maxabs, nz3 = [], 0
for i in range(300):
    a = predict(obs2, "manual")
    maxabs.append(float(np.abs(a).max()))
    z = (a - a_mean) / np.maximum(a_std, 1e-8)
    nz3 += int((np.abs(z) > 3).any())
    r = env_step(a)
    obs2, reward, done = r[0], r[1], r[2]
    if i % 50 == 0:
        print(f"step {i}: max|a|={maxabs[-1]:.3f} reward={float(np.max(np.asarray(reward))):.3f}")
    if bool(np.max(np.asarray(done))):
        print(f"episode 在 step {i} 结束 (done)")
        break
print("整集动作 max|a|: 最大 %.3f, 中位 %.3f" % (max(maxabs), float(np.median(maxabs))))
print("出现 |z|>3 的步数:", nz3, "/ 300")
info = r[-1] if len(r) >= 5 else {}
print("最终 info:", {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in info.items()} if isinstance(info, dict) else info)
print("\n完成")
