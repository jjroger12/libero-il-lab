"""probe11: 训练范围取证 + 离线模仿测试(格式×相机映射×任务对照)"""
import glob, io, json, os
import numpy as np
import torch

def sec(t):
    print("\n" + "=" * 62 + f"\n== {t}\n" + "=" * 62)

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Harrysunshine--libero-act-sim-goal/snapshots/*/"))[0].rstrip("/")

sec("1. 本地取证: 训练统计量的样本数 (多任务 vs 单任务)")
from safetensors.numpy import load_file
post = load_file(os.path.join(SNAP, "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
for k in sorted(post):
    if k.endswith(".count"):
        print(k, "=", int(np.asarray(post[k]).ravel()[0]), "帧")
print("参照: 整个 libero_goal 套件 ≈ 273465 帧 (我们注入的 stats 来源)")
print("→ 若 action.count ≈ 273465: 用整个套件训练且无任务输入 = 结构性无法区分任务")

sec("2. 权重里有没有文本/语言编码器")
from safetensors import safe_open
with safe_open(os.path.join(SNAP, "model.safetensors"), "np") as f:
    keys = list(f.keys())
print(len(keys), "个权重张量")
hits = [k for k in keys if any(s in k.lower() for s in ("text", "lang", "token", "clip", "t5", "bert"))]
print("文本相关张量:", hits[:15] or "无 —— 确认无任务条件")

sec("3. config.json 全量键 (找训练痕迹)")
cfg = json.load(open(os.path.join(SNAP, "config.json")))
print("顶层键:", list(cfg.keys()))

sec("4. 在线: 模型仓库 README + 数据集切片")
DS = "lerobot/libero_goal"
os.environ["HF_HUB_OFFLINE"] = "0"
try:
    from huggingface_hub import HfApi, hf_hub_download
    files = HfApi().list_repo_files("Harrysunshine/libero-act-sim-goal")
    print("模型仓库文件:", files)
    rd = [f for f in files if "readme" in f.lower()]
    if rd:
        print(open(hf_hub_download("Harrysunshine/libero-act-sim-goal", rd[0]), errors="replace").read()[:2000])
    info = json.load(open(hf_hub_download(DS, "meta/info.json", repo_type="dataset")))
    print("数据集 features:", list(info["features"].keys()))
    print("total_episodes:", info.get("total_episodes"), "| fps:", info.get("fps"))
    print("data_path 模板:", info.get("data_path"))
except Exception as e:
    print("在线部分失败:", type(e).__name__, e)
    raise SystemExit("网络不可用, 但第 1~3 节已是关键证据, 先贴这个文件")

sec("5. 定位 bowl-plate 任务的集 + 对照任务的集")
import pandas as pd
ep_files = [f for f in files if f.startswith("meta/episodes")][:2] if False else None
all_ds_files = HfApi().list_repo_files(DS, repo_type="dataset")
ep_meta = [f for f in all_ds_files if f.startswith("meta/episodes")][:2]
ep = pd.concat([pd.read_parquet(hf_hub_download(DS, f, repo_type="dataset")) for f in ep_meta])
print("episode 元数据列:", ep.columns.tolist())
mask = ep["tasks"].apply(lambda ts: any(("bowl" in t.lower() and "plate" in t.lower()) for t in ts))
bp_eps = ep.loc[mask, "episode_index"].tolist()
other_eps = ep.loc[~mask, "episode_index"].tolist()
print("bowl-plate 集数:", len(bp_eps), "| 其他任务集数:", len(other_eps))
if not bp_eps:
    print("可用任务样例:", ep["tasks"].iloc[0], ep["tasks"].iloc[len(ep)//2])
    raise SystemExit("没找到 bowl-plate 任务, 把上面任务样例贴给我")
PICK = [bp_eps[0], other_eps[0]]
tmpl = info["data_path"]
dfs = {}
for ei in PICK:
    p = tmpl.format(chunk_index=ei // info.get("chunks_size", 1000), episode_index=ei) \
        if "{" in tmpl else f"data/chunk-000/episode_{ei:06d}.parquet"
    dfs[ei] = pd.read_parquet(hf_hub_download(DS, p, repo_type="dataset"))
    print(f"episode {ei}: {len(dfs[ei])} 帧, 任务={dfs[ei]['task'].iloc[0] if 'task' in dfs[ei] else ep[ep.episode_index==ei]['tasks'].iloc[0]}")

from PIL import Image
def dec(row, col):
    b = row[col]["bytes"] if isinstance(row[col], dict) else row[col]
    return np.array(Image.open(io.BytesIO(b)).convert("RGB"))
r0 = dfs[PICK[0]].iloc[0]
img_keys = [k for k in dfs[PICK[0]].columns if k.startswith("observation.images")]
print("图像列:", img_keys)
for k in img_keys:
    a = dec(r0, k)
    print(f"{k}: shape={a.shape} mean={a.mean():.1f} -> 已存 /tmp/ds_{k.split('.')[-1]}.png")
    Image.fromarray(a).save(f"/tmp/ds_{k.split('.')[-1]}.png")

sec("6. 离线模仿矩阵: 预测动作 vs 数据集真实动作")
from lerobot.policies.act.modeling_act import ACTPolicy
policy = ACTPolicy.from_pretrained(SNAP)
policy.eval(); policy.to("cuda")
official = json.load(open("/tmp/libero_stats.json"))
s_mean = torch.tensor(np.asarray(post["observation.state.mean"], np.float32).reshape(1, -1))
s_std = torch.tensor(np.asarray(post["observation.state.std"], np.float32).reshape(1, -1))
a_mean = np.asarray(post["action.mean"], np.float32).reshape(-1)
a_std = np.asarray(post["action.std"], np.float32).reshape(-1)
k1, k2 = img_keys[0], img_keys[1]

def prep(row, norm, swap):
    a1, a2 = dec(row, k1), dec(row, k2)
    if swap:
        a1, a2 = a2, a1
    state = torch.tensor(np.array(row["observation.state"], np.float32)).reshape(1, -1)
    out = {"observation.state": ((state - s_mean) / s_std).to("cuda")}
    for key, arr in ((k1, a1), (k2, a2)):
        x = torch.from_numpy(arr).float().reshape(1, *arr.shape).permute(0, 3, 1, 2) / 255.0
        if norm:
            m = torch.tensor(np.array(official[key]["mean"], np.float32)).view(1, 3, 1, 1)
            sd = torch.tensor(np.array(official[key]["std"], np.float32)).view(1, 3, 1, 1)
            x = (x - m) / sd
        out[key] = x.to("cuda")
    return out

@torch.no_grad()
def chunk_pred(obs):
    try:
        policy.reset()
    except Exception:
        pass
    torch.manual_seed(0)
    fn = getattr(policy, "predict_action_chunk", None)
    if fn is not None:
        a = fn(dict(obs)).detach().float().cpu().numpy()
        a = a[0] if a.ndim == 3 else a.reshape(1, -1)
    else:
        a = policy.select_action(dict(obs)).detach().float().cpu().numpy().reshape(1, -1)
    return a * a_std + a_mean  # 去归一化到数据集动作空间

for ei in PICK:
    df = dfs[ei]
    anchors = np.linspace(0, len(df) - 12, 15).astype(int)
    print(f"--- episode {ei} ---")
    for norm in (True, False):
        for swap in (False, True):
            es = []
            for i in anchors:
                pred = chunk_pred(prep(df.iloc[i], norm, swap))
                gt = np.stack([np.asarray(df.iloc[i + k]["action"], np.float32) for k in range(10)])
                es.append(float(np.abs(pred[:10] - gt).mean()))
            print(f"norm={norm} swap={swap}: 平均|pred-gt| = {np.mean(es):.4f}")
print("\n完成")
