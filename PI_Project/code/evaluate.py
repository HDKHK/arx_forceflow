"""用官方π0处理器和采样器，同时评估前8步及完整预测窗口。

输入：pretrained_model目录、项目配置；输出：真实单位metrics.json和predictions.npz。
每个窗口只推理一次，再分别统计各预测长度；补齐标签不参与指标。
关节误差使用度，夹爪保持原始单位，不连接机器人。
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors


def action_metrics(predicted, target, identities, seed):
    """统计同一批有效窗口；输入为[N,预测步数,7]原单位数组及原始帧身份。"""
    joint_error = np.rad2deg(np.abs(predicted[..., :6] - target[..., :6]))
    grip_error = np.abs(predicted[..., 6] - target[..., 6])
    worst = np.unravel_index(np.argmax(joint_error), joint_error.shape)

    return {
        "seed": seed, "windows": len(predicted), "steps": predicted.shape[1],
        "joint_mae_deg": float(joint_error.mean()),
        "joint_p95_deg": float(np.quantile(joint_error, .95)),
        "joint_max_deg": float(joint_error.max()),
        "joint_fraction_above_2deg": float((joint_error > 2).mean()),
        "window_fraction_above_2deg": float((joint_error.max(axis=(1, 2)) > 2).mean()),
        "per_step_joint_mae_deg": joint_error.mean(axis=(0, 2)).tolist(),
        "per_step_joint_max_deg": joint_error.max(axis=(0, 2)).tolist(),
        "per_joint_mae_deg": joint_error.mean(axis=(0, 1)).tolist(),
        "per_joint_max_deg": joint_error.max(axis=(0, 1)).tolist(),
        "worst_source_frame_index": int(identities[worst[0]]),
        "worst_prediction_step": int(worst[1]), "worst_joint_index": int(worst[2]),
        "gripper_mae_raw": float(grip_error.mean()),
        "gripper_max_raw": float(grip_error.max()),
        "per_step_gripper_mae_raw": grip_error.mean(axis=0).tolist(),
        "per_step_gripper_max_raw": grip_error.max(axis=0).tolist(),
    }


def evaluate(config: dict, checkpoint: Path, output_dir: str | None, *, policy=None) -> dict:
    """前8步保留原验收口径，完整窗口单独报告；可复用训练中当前policy。"""
    checkpoint = checkpoint.resolve()
    output = Path(output_dir or checkpoint.parent / "action_evaluation")
    output.mkdir(parents=True, exist_ok=True)

    report = json.loads((Path(config["dataset_root"]) / "conversion_report.json").read_text())
    held_out = [x for x in report["episodes"] if x["split"] == "val"]
    meta = LeRobotDatasetMetadata(config["repo_id"], root=config["dataset_root"])

    if policy is None:
        policy_config = PreTrainedConfig.from_pretrained(checkpoint)
        policy_config.device = "cuda"
        policy = make_policy(policy_config, ds_meta=meta, pretrained_path=checkpoint)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config, pretrained_path=checkpoint,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )

    # 单步观测，标签从当前行开始；始终生成并保存完整预测窗口。
    prediction_steps = policy.config.chunk_size
    primary_steps = config["evaluation"]["n_action_steps"]
    horizons = sorted(set(config["evaluation"].get("report_horizons", [primary_steps])
                          + [primary_steps, prediction_steps]))
    if not all(1 <= h <= prediction_steps for h in horizons):
        raise ValueError("评估长度不能超过模型预测长度。")

    dataset = LeRobotDataset(
        config["repo_id"], root=config["dataset_root"],
        episodes=[x["episode_index"] for x in held_out],
        delta_timestamps={"action": [i / meta.fps for i in range(prediction_steps)]},
        return_uint8=True,
    )

    # 每条轨迹单独生成起点，并记录剩余真实标签数；不让尾部补齐进入指标。
    anchors, valid_steps = [], []
    offset = 0
    for episode in held_out:
        count = max(0, episode["frames"] - min(horizons) + 1)
        anchors.extend(range(offset, offset + count))
        valid_steps.extend(min(prediction_steps, episode["frames"] - i) for i in range(count))
        offset += episode["frames"]
    valid_steps = np.asarray(valid_steps, dtype=np.int64)
    if not all(np.any(valid_steps >= h) for h in horizons):
        raise ValueError("验证轨迹没有足够长的完整动作窗口。")

    loader = DataLoader(
        Subset(dataset, anchors), batch_size=config["evaluation"]["batch_size"],
        shuffle=False, num_workers=2,
    )
    predictions, targets, identities = [], [], []
    metrics_by_horizon = {str(h): [] for h in horizons}
    common_cohort_metrics = []

    for seed in config["evaluation"]["seeds"]:
        seed_predictions, seed_targets, seed_ids = [], [], []
        for batch_index, batch in enumerate(loader):
            labels = batch["action"].float().numpy().copy()
            original_ids = batch["source_frame_index"].reshape(-1).tolist()

            for key in meta.camera_keys:
                if batch[key].dtype == torch.uint8:
                    batch[key] = batch[key].float() / 255.0

            # 每个原始帧身份固定噪声，避免batch或读取顺序改变采样条件。
            noises = []
            for identity in original_ids:
                generator = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + identity)
                noises.append(torch.randn(
                    prediction_steps, policy.config.max_action_dim, generator=generator
                ))
            noise = torch.stack(noises).to("cuda")

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                prepared = preprocessor(batch)
                normalized = policy.predict_action_chunk(prepared, noise=noise)
                actions = postprocessor(normalized).float().cpu().numpy()

            seed_predictions.append(actions)
            seed_targets.append(labels)
            seed_ids.extend(original_ids)
            if batch_index % 100 == 0:
                print(f"seed={seed}，完成批次 {batch_index+1}/{len(loader)}", flush=True)

        predicted = np.concatenate(seed_predictions)
        target = np.concatenate(seed_targets)
        source_ids = np.asarray(seed_ids, dtype=np.int64)
        if not np.isfinite(predicted).all() or not np.isfinite(target).all():
            raise ValueError("动作预测或标签含非有限数值。")
        if predicted.shape != target.shape or len(predicted) != len(valid_steps):
            raise ValueError("预测形状或窗口顺序与标签不一致。")

        for horizon in horizons:
            keep = valid_steps >= horizon
            metrics_by_horizon[str(horizon)].append(action_metrics(
                predicted[keep, :horizon], target[keep, :horizon], source_ids[keep], seed,
            ))

        # 额外提供同一批完整长窗口上的前8步，便于区分长步退化与样本差异。
        keep = valid_steps >= max(horizons)
        common_cohort_metrics.append(action_metrics(
            predicted[keep, :primary_steps], target[keep, :primary_steps], source_ids[keep], seed,
        ))
        predictions.append(predicted)
        targets.append(target)
        identities.append(source_ids)

    # 尾部可能保存重复补齐标签，使用valid_action_steps识别；指标已排除这些位置。
    np.savez_compressed(
        output / "predictions.npz", predictions=np.stack(predictions), targets=np.stack(targets),
        source_frame_indices=np.stack(identities), valid_action_steps=valid_steps,
        seeds=np.asarray(config["evaluation"]["seeds"]),
    )
    passed_by_horizon = {
        key: all(m["joint_max_deg"] <= 2 for m in values)
        for key, values in metrics_by_horizon.items()
    }
    result = {
        "checkpoint": str(checkpoint), "dataset_root": config["dataset_root"],
        "normalization": "training-only MEAN_STD",
        "steps": primary_steps, "prediction_steps": prediction_steps,
        "episodes": held_out, "metrics": metrics_by_horizon[str(primary_steps)],
        "metrics_by_horizon": metrics_by_horizon,
        "primary_steps_on_full_horizon_cohort": common_cohort_metrics,
        "common_cohort_horizon": max(horizons),
        "acceptance_joint_max_deg": 2.0, "acceptance_steps": primary_steps,
        "passed": passed_by_horizon[str(primary_steps)], "passed_by_horizon": passed_by_horizon,
        "scope": "offline open-loop action-label error; not robot task success",
    }
    (output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result
