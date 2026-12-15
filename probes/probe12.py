"""probe12: 作者配置取证 + 数据集修正 + 离线模仿矩阵(norm×swap)"""
import glob, json, os
import numpy as np
import torch
os.environ["HF_HUB_OFFLINE"] = "0"

def sec(t):
    print("\n" + "=" * 62 + f"\n== {t}\n" + "=" * 62)

SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Harrysunshine--libero-act-sim-goal/snapshots/*/"))[0].rstrip("/")
REPO, DS = "Harrysunshine/libero-act-sim-goal", "lerobot/libero"
from huggingface_hub import hf_hub_download, HfApi

sec("1. 作者的 train_config.json (训练权威记录)")
tc = json.load(open(hf_hub_download(REPO, "train_config.json")))
print(json.dumps(tc, indent=1, ensure_ascii=False)[:5000])

sec("2. 作者的 eval_summary.json (100% 那次 eval 的完整配置)")
es = json.load(open(hf_hub_download(REPO, "eval_summary.json")))
print(json.dumps(es, indent=1, ensure_ascii=False)[:7000])

sec("3. README 被截断的后半部分")
rd = open(hf_hub_download(REPO, "README.md"), errors="replace").read()
print("总长:", len(rd)); print(rd[1900:])

sec("4. config.json 杂项")
cfg = json.load(open(os.path.join(SNAP, "config.json")))
for k in ("pretrained_path", "repo_id", "tags"):
    print(k, "=", cfg.get(k))

sec("5. 数据集 meta (正确 repo: lerobot/libero)")
info = json.load(open(hf_hub_download(DS, "meta/info.json", repo_type="dataset")))
print("features:", list(info["features"].keys()))
print("fps:", info.get("fps"), "| total_episodes:", info.get("total_episodes"),
      "| total_frames:", info.get("total_frames"))

sec("6. 定位 bowl-plate 任务的集")
import pandas as pd
files = HfApi().list_repo_files(DS, repo_type="dataset")
ep_files = [f for f in files if "meta/episodes" in f][:3]
print("episodes 元数据文件:", ep_files)
ep = pd.concat([pd.read_parquet(hf_hub_download(DS, f, repo_type="dataset")) for f in ep_files])
print("列:", ep.columns.tolist())
mask = ep["tasks"].apply(lambda ts: any(("bowl" in t.lower() and "plate" in t.lower()) for t in ts))
bp = ep.loc[mask, "episode_index"].tolist()
other = ep.loc[~mask, "episode_index"].tolist()
print("bowl-plate 集:", len(bp), bp[:5], "| 其他任务集:", len(other))
if not bp:
    print("任务样例:", ep["tasks"].iloc[0], "|", ep["tasks"].iloc[len(ep)//2])
    raise SystemExit("没匹配到 bowl-plate, 把任务样例贴给我")

sec("7. 离线模仿矩阵: norm × swap (真实训练帧裁决相机顺序与格式)")
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from safetensors.numpy import load_file
policy = ACTPolicy.from_pretrained(SNAP); policy.eval(); policy.to("cuda")
post = load_file(os.path.join(SNAP, "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
official = json.load(open("/tmp/libero_stats.json"))
s_mean = torch.tensor(np.asarray(post["observation.state.mean"], np.float32).reshape(1, -1))
s_std = torch.tensor(np.asarray(post["observation.state.std"], np.float32).reshape(1, -1))
a_mean = np.asarray(post["action.mean"], np.float32).reshape(-1)
a_std = np.asarray(post["action.std"], np.float32).reshape(-1)

for ei in (bp[0], other[0]):
    ds = LeRobotDataset(DS, episodes=[ei])
    print(f"--- episode {ei}: {len(ds)} 帧, fps={ds.fps} ---")
    try:
        st = ds.meta.stats
        for k in ("observation.images.image", "observation.images.image2"):
            if k in st:
                print(k, "数据集官方 mean:", np.round(np.asarray(st[k]["mean"]).ravel(), 4))
    except Exception as e:
        print("meta.stats 读取跳过:", e)

    def prep(item, norm, swap):
        def im(k):
            x = item[k]
            x = x.float() / 255 if x.max() > 1.5 else x.float()
            return x.unsqueeze(0)
        i1, i2 = im("observation.images.image"), im("observation.images.image2")
        if swap: i1, i2 = i2, i1
        out = {"observation.state": ((item["observation.state"].float().reshape(1, -1) - s_mean) / s_std).to("cuda")}
        for key, x in (("observation.images.image", i1), ("observation.images.image2", i2)):
            if norm:
                m = torch.tensor(np.array(official[key]["mean"], np.float32)).view(1, 3, 1, 1)
                sd = torch.tensor(np.array(official[key]["std"], np.float32)).view(1, 3, 1, 1)
                x = (x - m) / sd
            out[key] = x.to("cuda")
        return out

    @torch.no_grad()
    def chunk_pred(obs):
        try: policy.reset()
        except Exception: pass
        torch.manual_seed(0)
        fn = getattr(policy, "predict_action_chunk", None)
        a = fn(dict(obs)).detach().float().cpu().numpy() if fn else \
            policy.select_action(dict(obs)).detach().float().cpu().numpy().reshape(1, -1)
        a = a[0] if a.ndim == 3 else a
        return a * a_std + a_mean

    anchors = np.linspace(0, len(ds) - 12, 10).astype(int)
    for norm in (True, False):
        for swap in (False, True):
            es_ = []
            for i in anchors:
                pred = chunk_pred(prep(ds[int(i)], norm, swap))
                gt = np.stack([np.asarray(ds[int(i) + k]["action"], np.float32) for k in range(10)])
                es_.append(float(np.abs(pred[:10] - gt).mean()))
            print(f"norm={norm} swap={swap}: 平均|pred-gt| = {np.mean(es_):.4f}")
print("\n完成")
