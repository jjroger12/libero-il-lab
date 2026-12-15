import glob, json, os
import numpy as np
import torch
os.environ["HF_HUB_OFFLINE"] = "0"
SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Harrysunshine--libero-act-sim-goal/snapshots/*/"))[0].rstrip("/")
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from safetensors.numpy import load_file
policy = ACTPolicy.from_pretrained(SNAP); policy.eval(); policy.to("cuda")
post = load_file(os.path.join(SNAP, "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
official = json.load(open("/tmp/libero_stats.json"))
s_mean = torch.tensor(np.asarray(post["observation.state.mean"], np.float32).reshape(1, -1))
s_std = torch.tensor(np.asarray(post["observation.state.std"], np.float32).reshape(1, -1))
a_mean = np.asarray(post["action.mean"], np.float32).reshape(-1)
a_std = np.asarray(post["action.std"], np.float32).reshape(-1)
for ei in (379, 422, 0):   # 前两个=训练集内(bowl-plate), 0=对照(不在49集列表)
    ds = LeRobotDataset("lerobot/libero", episodes=[ei])
    print(f"--- episode {ei}: {len(ds)} 帧 ---")
    if ei == 379:
        try:
            for k in ("observation.images.image", "observation.images.image2"):
                st = ds.meta.stats[k]
                print(k, "\n  官方mean:", np.round(np.asarray(st["mean"]).ravel(), 4),
                      "\n  我们注入:", np.round(np.array(official[k]["mean"]), 4))
        except Exception as e:
            print("stats 对照跳过:", e)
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
        a = policy.predict_action_chunk(dict(obs)).detach().float().cpu().numpy()
        a = a[0] if a.ndim == 3 else a.reshape(1, -1)
        return a * a_std + a_mean
    anchors = np.linspace(0, len(ds) - 12, 8).astype(int)
    for norm in (True, False):
        for swap in (False, True):
            es = []
            for i in anchors:
                pred = chunk_pred(prep(ds[int(i)], norm, swap))
                gt = np.stack([np.asarray(ds[int(i) + k]["action"], np.float32) for k in range(10)])
                es.append(float(np.abs(pred[:10] - gt).mean()))
            print(f"norm={norm} swap={swap}: 平均|pred-gt| = {np.mean(es):.4f}")
