#!/usr/bin/env bash
# 用途：核对当前配置和已准备的数据，然后启动官方LeRobot π0动作专家训练。
# 调用：bash start_training.sh；仅检查：bash start_training.sh --check-only。
# 参数均来自config.yaml；可用PI_PROJECT_CONFIG指定另一份配置的绝对路径。
# 不安装依赖或下载文件；输出位于配置指定的training.output_dir。
set -Eeuo pipefail
cd "$(dirname "$(readlink -f "$0")")"

CHECK_ONLY=0
case "${1:-}" in
    "") ;;
    --check-only) CHECK_ONLY=1 ;;
    *) echo "用法：bash start_training.sh [--check-only]"; exit 2 ;;
esac

export PI_PROJECT_CONFIG="${PI_PROJECT_CONFIG:-$PWD/config.yaml}"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="$PWD/.runtime/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_LEROBOT_HOME="$HF_HOME/lerobot" XDG_CACHE_HOME="$PWD/.runtime/cache"
export TORCH_HOME="$PWD/.runtime/cache/torch" TMPDIR="$PWD/.runtime/tmp"
# 权重和tokenizer已就绪，训练使用本地文件，不依赖代理或端口转发。
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

status() {
    .venv/bin/python -B - "$1" "${2:-}" <<'PY'
import datetime, json, os, sys
from pathlib import Path
record = {"stage": sys.argv[1], "detail": sys.argv[2], "pid": os.getppid(),
          "updated_at": datetime.datetime.now().astimezone().isoformat()}
Path("runs/pipeline_status.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
print(record, flush=True)
PY
}
trap 'status failed "line $LINENO; inspect the launcher or training log"' ERR

status verifying_dataset
.venv/bin/python -u -B - <<'PY'
import run, json, os, yaml, torch, zarr
import numpy as np
from pathlib import Path
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_train_eval_datasets
from lerobot.policies.pi0.configuration_pi0 import PI0Config

c = yaml.safe_load(Path(os.environ["PI_PROJECT_CONFIG"]).read_text())
report = json.loads((Path(c["dataset_root"]) / "conversion_report.json").read_text())
source = zarr.open_group(c["source_zarr"], mode="r")
assert source.attrs["ready"] and report["all_low_dim_and_source_ids_exact"]
assert Path(report["source_zarr"]).resolve() == Path(c["source_zarr"]).resolve()
assert report["repo_id"] == c["repo_id"] and report["task"] == c["task"]
assert c["model"]["n_obs_steps"] == 1
assert c["evaluation"]["interval"] % c["training"]["save_freq"] == 0
assert c["training"]["train_expert_only"]
assert torch.cuda.is_available() and torch.cuda.device_count() >= c["training"]["gpus"]

cfg = TrainPipelineConfig(
    dataset=DatasetConfig(repo_id=c["repo_id"], root=c["dataset_root"],
                          eval_split=c["dataset_eval_split"], use_imagenet_stats=False),
    policy=PI0Config(device="cpu", **c["model"]),
)
train, val = make_train_eval_datasets(cfg)
expected_train = [e["episode_index"] for e in report["episodes"] if e["split"] == "train"]
expected_val = [e["episode_index"] for e in report["episodes"] if e["split"] == "val"]
assert train.episodes == expected_train and val.episodes == expected_val
assert len(train) + len(val) == report["frames"]
assert not set(train.episodes) & set(val.episodes)

normalizer = json.loads((Path(c["source_zarr"]).parent / "normalizer.json").read_text())
for key, field in [("observation.state", "qpos"), ("action", "action")]:
    assert int(np.asarray(train.meta.stats[key]["count"]).item()) == len(train)
    for name in ["mean", "std"]:
        np.testing.assert_allclose(train.meta.stats[key][name], normalizer[field][name], rtol=1e-6, atol=1e-7)

row = val[0]
first_val = next(e for e in report["episodes"] if e["split"] == "val")
start = first_val["source_start"]
horizon = c["model"]["chunk_size"]
assert row["action"].shape == (horizon, 7) and row["observation.state"].shape == (7,)
np.testing.assert_array_equal(row["action"].numpy(), source["data/action"][start:start+horizon])
for camera in c["camera_names"]:
    assert row[f"observation.images.{camera}"].shape == (3, 240, 320)
assert c["evaluation"]["n_action_steps"] <= horizon
assert all(1 <= h <= horizon for h in c["evaluation"]["report_horizons"])
assert horizon in c["evaluation"]["report_horizons"]

provenance = json.loads(Path("runs/provenance.json").read_text())
assert (Path(c["base_model"]) / "model.safetensors").stat().st_size == provenance["model_bytes"]
print(f"核对通过：训练{len(train.episodes)}条/{len(train)}帧；验证{len(val.episodes)}条/{len(val)}帧。", flush=True)
print(f"单步观测→当前行开始{horizon}步动作；评估{c['evaluation']['report_horizons']}步，各自排除补齐标签。", flush=True)
print(f"训练{c['training']['steps']}步；每卡batch{c['training']['batch_size_per_gpu']}×{c['training']['gpus']}卡；BF16；无梯度累积。", flush=True)
PY

if [[ "$CHECK_ONLY" == 1 ]]; then
    status ready "preflight checks passed; training has not started"
    exit 0
fi

OUTPUT_DIR=$(.venv/bin/python -B -c 'import os,yaml; print(yaml.safe_load(open(os.environ["PI_PROJECT_CONFIG"]))["training"]["output_dir"])')
RUN_NAME=$(basename "$OUTPUT_DIR")
status training "config=$PI_PROJECT_CONFIG; log=runs/$RUN_NAME.log"
.venv/bin/python -u -B run.py train --config "$PI_PROJECT_CONFIG" 2>&1 | tee -a "runs/$RUN_NAME.log"
# 保存回调已执行最终动作评估，不重复评估或查找旧实验的检查点。
status complete "training and periodic action evaluations completed; inspect $OUTPUT_DIR"
