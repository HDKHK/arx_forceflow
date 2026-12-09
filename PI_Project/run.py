"""π0 实验入口：数据转换、权重下载、官方训练、离线动作评估。

用法：.venv/bin/python -B run.py convert|download|train|evaluate
训练小检查：run.py train --steps 2 --gpus 1 --output-dir runs/integration
离线评估：run.py evaluate --checkpoint runs/.../pretrained_model
所有新文件与缓存均位于本项目；原 DP 数据及代码只读。
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent

# 在导入 Hugging Face / PyTorch 之前指定缓存，避免写到用户 HOME。
for name, value in {
    "HF_HOME": ROOT / ".runtime/huggingface",
    "HF_HUB_CACHE": ROOT / ".runtime/huggingface/hub",
    "HF_DATASETS_CACHE": ROOT / ".runtime/huggingface/datasets",
    "HF_LEROBOT_HOME": ROOT / ".runtime/huggingface/lerobot",
    "XDG_CACHE_HOME": ROOT / ".runtime/cache",
    "TORCH_HOME": ROOT / ".runtime/cache/torch",
    "TMPDIR": ROOT / ".runtime/tmp",
}.items():
    os.environ[name] = str(value)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(ROOT / "code"))

import yaml


def train(config: dict, args) -> None:
    """直接调用官方训练器；batch_size 为每卡真实 batch，不作梯度累积。"""
    settings = config["training"]
    if config["evaluation"]["interval"] % settings["save_freq"]:
        raise ValueError("动作评估由保存回调触发，evaluation.interval必须是save_freq的整数倍。")
    steps = args.steps or settings["steps"]
    gpus = args.gpus or settings["gpus"]
    output = Path(args.output_dir or settings["output_dir"]).resolve()

    report = json.loads((Path(config["dataset_root"]) / "conversion_report.json").read_text())
    assert report["all_low_dim_and_source_ids_exact"]
    model_file = Path(config["base_model"]) / "model.safetensors"
    if model_file.stat().st_size != 14005618584:
        raise RuntimeError("π0 基座权重尚未完整下载，不能启动训练。")

    command = [sys.executable]
    if gpus > 1:
        command += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}", "--module"]
    else:
        if steps < 100:
            command += ["-m"]
    # 两步显存检查直接用官方入口；正式训练通过外围保存回调增加动作评估。
    if steps >= 100:
        if gpus > 1:
            command.pop()  # 移除 --module，改为执行项目外围入口脚本。
        command += [str(ROOT / "code/train_with_evaluation.py")]
    else:
        command += ["lerobot.scripts.lerobot_train"]
    command += [
        f"--dataset.repo_id={config['repo_id']}",
        f"--dataset.root={config['dataset_root']}",
        f"--dataset.eval_split={config.get('dataset_eval_split', 0.01)}",
        "--dataset.use_imagenet_stats=false",
        "--policy.type=pi0",
        f"--policy.n_obs_steps={config.get('model', {}).get('n_obs_steps', 1)}",
        f"--policy.chunk_size={config.get('model', {}).get('chunk_size', 50)}",
        f"--policy.n_action_steps={config.get('model', {}).get('n_action_steps', 50)}",
        f"--policy.pretrained_path={config['base_model']}",
        "--policy.push_to_hub=false",
        "--policy.device=cuda",
        "--policy.dtype=bfloat16",
        "--policy.gradient_checkpointing=true",
        "--policy.compile_model=false",
        "--policy.use_relative_actions=false",
        "--policy.use_peft=false",
        "--policy.train_expert_only=true",
        "--accelerator.mixed_precision=bf16",
        "--accelerator.gradient_accumulation.steps=1",
        "--accelerator.init_process_group.timeout=7200",
        f"--parallelism.dp_replicate={gpus}",
        "--parallelism.dp_shard=1",
        "--policy.optimizer_lr=2.5e-5",
        "--policy.scheduler_warmup_steps=1000",
        "--policy.scheduler_decay_steps=30000",
        "--policy.scheduler_decay_lr=2.5e-6",
        f"--batch_size={settings['batch_size_per_gpu']}",
        f"--num_workers={settings['num_workers_per_gpu']}",
        f"--steps={steps}",
        f"--eval_steps={min(settings['eval_steps'], steps)}",
        f"--max_eval_samples={2 if steps < 100 else 0}",
        f"--save_freq={min(settings['save_freq'], steps)}",
        "--log_freq=10", "--env_eval_freq=0", "--trackio.enable=false",
        f"--seed={settings['seed']}", f"--output_dir={output}",
    ]
    if args.resume_checkpoint:
        checkpoint = Path(args.resume_checkpoint).resolve()
        saved_config = checkpoint / "pretrained_model/train_config.json"
        saved = json.loads(saved_config.read_text())
        if Path(saved["dataset"]["root"]).resolve() != Path(config["dataset_root"]).resolve():
            raise ValueError("续训数据集与当前配置不同；新数据实验需单独启动。")
        if saved["policy"]["chunk_size"] != config.get("model", {}).get("chunk_size", 50):
            raise ValueError("续训预测长度与当前配置不同。")
        metadata = json.loads((checkpoint / "training_state/training_step.json").read_text())
        if metadata["batch_size"] != settings["batch_size_per_gpu"] or metadata["dp_world_size"] != gpus:
            raise ValueError("本项目严格续训保持原batch和卡数。")
        if steps <= metadata["step"]:
            raise ValueError("目标总步数必须大于检查点已完成步数。")

        # 保留原调度实际长度；不能因延长steps而在恢复后突然抬高学习率。
        scheduler = saved["scheduler"]
        decay = min(saved["steps"], scheduler["num_decay_steps"])
        warmup = int(scheduler["num_warmup_steps"] * decay / scheduler["num_decay_steps"])
        entry = str(ROOT / "code/train_with_evaluation.py")
        command = command[:command.index(entry) + 1] + [
            f"--config_path={saved_config}", "--resume=true",
            f"--steps={steps}", f"--output_dir={output}",
            f"--scheduler.num_decay_steps={decay}",
            f"--scheduler.num_warmup_steps={warmup}",
        ]
        print(f"严格续训：从{metadata['step']}步恢复至总计{steps}步，保留优化器及已完成的学习率调度。", flush=True)

    print("官方训练命令：", " ".join(command), flush=True)
    env = os.environ.copy()
    env["PI_PROJECT_CONFIG"] = str(Path(args.config).resolve())
    subprocess.run(command, cwd=ROOT, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["convert", "download", "train", "evaluate"])
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--gpus", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--checkpoint")
    parser.add_argument("--resume-checkpoint", help="续训检查点目录，包含pretrained_model和training_state")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())

    if args.command == "convert":
        from convert_dataset import convert
        convert(config)

    elif args.command == "download":
        from huggingface_hub import snapshot_download
        import hashlib

        revision = "6e245399ad403ccf02b8112b73cfdc2633068f38"
        expected_sha = "8229fd9a7c3c2aafc1e223567b61b5fe3e25eef873bb4233928dbee4bd836303"
        model_dir = Path(config["base_model"])
        model_dir.mkdir(parents=True, exist_ok=True)
        weight = model_dir / "model.safetensors"
        partial = model_dir / "model.safetensors.partial"

        # curl 使用固定残片名；断网或程序退出后，已下载字节仍然保留。
        if not weight.exists():
            print(f"断点续传 π0 权重；已有 {partial.stat().st_size if partial.exists() else 0} 字节。", flush=True)
            import time
            import urllib.request

            url = f"https://huggingface.co/lerobot/pi0_base/resolve/{revision}/model.safetensors"
            for attempt in range(1, 31):
                offset = partial.stat().st_size if partial.exists() else 0
                if offset == 14005618584:
                    break
                request = urllib.request.Request(
                    url, headers={"Range": f"bytes={offset}-", "Accept-Encoding": "identity"},
                )
                try:
                    with urllib.request.urlopen(request, timeout=90) as response:
                        content_range = response.headers.get("Content-Range", "")
                        expected_prefix = f"bytes {offset}-"
                        if response.status != 206 or not content_range.startswith(expected_prefix):
                            raise RuntimeError(f"服务器未返回匹配的断点范围：{response.status}, {content_range}")
                        if not content_range.endswith("/14005618584"):
                            raise RuntimeError("服务器返回的权重总长度不匹配。")
                        # 仅追加写入；每次重试重新读取磁盘长度，禁止截断已有下载。
                        with partial.open("ab") as stream:
                            while block := response.read(1024 * 1024):
                                stream.write(block)
                    if partial.stat().st_size == 14005618584:
                        break
                except Exception as error:
                    print(f"下载中断，已保留 {partial.stat().st_size if partial.exists() else 0} 字节：{error}", flush=True)
                    if attempt == 30:
                        raise
                    time.sleep(10)
            if partial.stat().st_size != 14005618584:
                raise RuntimeError("π0 权重长度不完整，保留残片以便续传。")
            digest = hashlib.sha256()
            with partial.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected_sha:
                raise RuntimeError("π0 权重 SHA256 不匹配，不能用于训练。")
            partial.replace(weight)
            print("π0 完整权重 SHA256 校验通过。", flush=True)

        snapshot_download(
            "lerobot/pi0_base", revision=revision, local_dir=config["base_model"],
            allow_patterns=["*.json"], max_workers=2,
        )
        snapshot_download(
            "google/paligemma-3b-pt-224",
            allow_patterns=["tokenizer*", "special_tokens_map.json", "added_tokens.json"],
            max_workers=2,
        )

    elif args.command == "train":
        train(config, args)

    else:
        if not args.checkpoint:
            parser.error("evaluate 需要 --checkpoint 指定已保存的 pretrained_model 目录")
        from evaluate import evaluate
        evaluate(config, Path(args.checkpoint), args.output_dir)


if __name__ == "__main__":
    main()
