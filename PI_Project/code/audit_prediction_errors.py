"""只读复核已保存的π0预测：检查点趋势、保持姿态基线、采样方差和跨窗口连续性。

入口：项目虚拟环境python code/audit_prediction_errors.py。
输入：config.yaml及checkpoints/*/action_evaluation/predictions.npz，不加载模型或连接机器人。
输出：runs/prediction_error_audit.json。六关节按角度统计，夹爪不混入关节误差。
"""
import json
from pathlib import Path

import numpy as np
import yaml
import zarr

ROOT = Path(__file__).resolve().parents[1]


def summarize(error):
    """error为[N,H,6]的角度误差；返回平均、最大及窗口超2度比例。"""
    error = np.abs(error)
    return {
        "mae_deg": float(error.mean()),
        "max_deg": float(error.max()),
        "windows_above_2deg": float((error.max(axis=(1, 2)) > 2).mean()),
    }


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    source = zarr.open(config["source_zarr"], mode="r")
    qpos = source["data/qpos"][:]
    source_ids = source["meta/source_frame_indices"][:]
    position_by_id = {int(identity): i for i, identity in enumerate(source_ids)}
    reports = []
    checkpoint_root = Path(config["training"]["output_dir"]) / "checkpoints"

    for folder in sorted(checkpoint_root.iterdir()):
        saved = folder / "action_evaluation/predictions.npz"
        if not folder.name.isdigit() or not saved.exists():
            continue

        with np.load(saved) as data:
            prediction = data["predictions"]
            target = data["targets"]
            identities = data["source_frame_indices"]
            valid = data["valid_action_steps"]

        assert np.array_equal(identities, np.broadcast_to(identities[0], identities.shape))
        assert np.array_equal(target, np.broadcast_to(target[0], target.shape))
        positions = np.array([position_by_id[int(x)] for x in identities[0]])
        record = {"checkpoint_step": int(folder.name), "horizons": {}}

        for horizon in (8, 32):
            keep = valid >= horizon
            pred = np.rad2deg(prediction[:, keep, :horizon, :6].astype(np.float64))
            truth = np.rad2deg(target[0, keep, :horizon, :6].astype(np.float64))
            current = np.rad2deg(qpos[positions[keep], :6].astype(np.float64))
            mean_prediction = pred.mean(axis=0)
            bias_mse = float(((mean_prediction - truth) ** 2).mean())
            variance = float(((pred - mean_prediction) ** 2).mean())
            total_mse = float(((pred - truth) ** 2).mean())
            assert np.isclose(total_mse, bias_mse + variance)

            result = {
                "windows": int(keep.sum()),
                "model_each_seed": [summarize(p - truth) for p in pred],
                "hold_current_qpos_baseline": summarize(np.broadcast_to(current[:, None], truth.shape) - truth),
                "three_seed_mean_diagnostic_only": summarize(mean_prediction - truth),
                "mse_decomposition": {
                    "total_deg_squared": total_mse,
                    "empirical_three_seed_variance_fraction": variance / total_mse,
                    "empirical_three_seed_mean_bias_fraction": bias_mse / total_mse,
                    "note": "有限3种子分解；平均预测不是无偏真实均值，也不是部署性能。",
                },
                "per_step_mae_deg": np.abs(pred - truth).mean(axis=(0, 1, 3)).tolist(),
            }

            # 旧窗口k+1和下一窗口k对应同一个真实目标帧；排除轨迹边界与补齐。
            overlap = min(horizon, 31)
            pair = np.where((np.diff(identities[0]) == 1)
                            & (valid[:-1] >= overlap + 1)
                            & (valid[1:] >= overlap))[0]
            assert np.array_equal(target[:, pair, 1:overlap + 1], target[:, pair + 1, :overlap])
            difference = np.abs(np.rad2deg(
                prediction[:, pair, 1:overlap + 1, :6]
                - prediction[:, pair + 1, :overlap, :6]
            ))
            result["same_target_adjacent_window_difference"] = {
                "pairs": len(pair), "overlap_steps": overlap,
                "mean_deg": float(difference.mean()), "max_deg": float(difference.max()),
                "note": "每个观测的噪声独立，混合条件与噪声变化；不是实机相邻指令跳变。",
            }
            record["horizons"][str(horizon)] = result

        reports.append(record)

    output = ROOT / "runs/prediction_error_audit.json"
    output.write_text(json.dumps(reports, ensure_ascii=False, indent=2))
    print(output)
    for record in reports:
        print("checkpoint", record["checkpoint_step"])
        for horizon, result in record["horizons"].items():
            print(horizon, json.dumps({
                "model_mae": float(np.mean([m["mae_deg"] for m in result["model_each_seed"]])),
                "model_max": max(m["max_deg"] for m in result["model_each_seed"]),
                "hold": result["hold_current_qpos_baseline"],
                "seed_mean": result["three_seed_mean_diagnostic_only"],
                "variance_fraction": result["mse_decomposition"]["empirical_three_seed_variance_fraction"],
                "continuity": result["same_target_adjacent_window_difference"],
            }, ensure_ascii=False))


if __name__ == "__main__":
    main()
