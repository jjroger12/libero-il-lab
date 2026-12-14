#!/usr/bin/env python

def main():
    """自训驱动 v4: 纯 argv + policy.push_to_hub=false + try_load 安全网 + validate 兜底
    + num_workers 可调 (默认 0: worker 崩溃的根因无关解)."""
    import argparse, json, os, sys
    from lerobot.scripts.lerobot_train import train as train_fn
    from lerobot.datasets import dataset_reader
    import lerobot.configs.train as T

    _orig = dataset_reader.DatasetReader.try_load
    def _safe(self):
        try:
            return _orig(self)
        except Exception as e:
            print(f"[lab] try_load 异常已转 False: {type(e).__name__}", flush=True)
            return False
    dataset_reader.DatasetReader.try_load = _safe

    _ov = T.TrainPipelineConfig.validate
    def _pv(self):
        try:
            _ov(self)
        except ValueError as e:
            if "repo_id" in str(e) or "push the model" in str(e):
                print("[lab] 兜底补丁吞掉 repo_id 检查", flush=True); return
            raise
    T.TrainPipelineConfig.validate = _pv

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--save_freq", type=int, default=500)
    ap.add_argument("--num_workers", type=int, default=0)
    A = ap.parse_args()

    tt = json.load(open("/tmp/target_task.json"))
    uig = open("/tmp/author_imgstats.txt").read().strip() if os.path.exists("/tmp/author_imgstats.txt") else "false"
    print(f"[lab] use_imagenet_stats={uig} | num_workers={A.num_workers} | 纯 argv 路径", flush=True)

    args = ["--policy.type=act", "--policy.chunk_size=100", "--policy.n_obs_steps=1",
            "--policy.kl_weight=10", "--policy.optimizer_lr=1e-5",
            "--policy.push_to_hub=false",
            "--dataset.repo_id=lerobot/libero",
            "--dataset.episodes=" + json.dumps(tt["episodes"], separators=(",", ":")),
            f"--dataset.use_imagenet_stats={uig}",
            "--env.type=libero", "--env.task=libero_goal",
            "--env.task_ids=" + json.dumps([tt["env_task_id"]], separators=(",", ":")),
            f"--batch_size={A.batch_size}", f"--steps={A.steps}",
            f"--save_freq={A.save_freq}", f"--num_workers={A.num_workers}", "--seed=1000",
            f"--output_dir={A.output_dir}", "--trackio.enable=false"]

    sys.argv = ["lerobot-train"] + args
    train_fn()
    print("[lab] train() 正常返回", flush=True)

if __name__ == "__main__":
    main()
