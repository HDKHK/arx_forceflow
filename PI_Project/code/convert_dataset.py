"""将裁剪后的原始 Zarr 转为官方 LeRobotDataset（RGB 无损图片格式）。

入口由项目 run.py 调用；输入为 config.yaml，输出为 data/ 下的数据集和转换报告。
qpos/action 保留原单位和顺序，不在这里归一化；训练时使用官方处理器。
"""

import json
from pathlib import Path

import numpy as np
import zarr

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.io_utils import load_stats, write_stats


def convert(config: dict) -> None:
    source = Path(config["source_zarr"])
    output = Path(config["dataset_root"])

    if output.exists():
        raise FileExistsError(f"输出已存在，请先检查，避免覆盖：{output}")

    cache = zarr.open_group(str(source), mode="r")
    if not cache.attrs.get("ready", False):
        raise RuntimeError("源 Zarr 尚未完成逐块核对，不能转换。")
    split = json.loads((source.parent / "episode_split.json").read_text())
    names = cache.attrs["settings"]["episodes"]
    ends = np.asarray(cache["meta/episode_ends"][:], dtype=np.int64)
    starts = np.r_[0, ends[:-1]]
    bounds = dict(zip(names, zip(starts.tolist(), ends.tolist()), strict=True))

    assert not set(split["train"]) & set(split["val"])
    assert set(names) == set(split["train"]) | set(split["val"])
    # 单任务按末尾轨迹留出，数量与官方 eval_split 向上取整规则一致。
    assert int(np.ceil(len(names) * config.get("dataset_eval_split", 0.01))) == len(split["val"])

    joint_names = [f"joint_{i}" for i in range(6)] + ["gripper"]
    features = {
        "observation.state": {"dtype": "float32", "shape": (7,), "names": joint_names},
        "action": {"dtype": "float32", "shape": (7,), "names": joint_names},
        "source_timestamp": {"dtype": "float64", "shape": (1,), "names": ["seconds"]},
        "source_frame_index": {"dtype": "int64", "shape": (1,), "names": ["original_global_index"]},
    }

    if "eef" in cache["data"]:
        # 仅供核查，不作为模型 observation 输入。
        features["source_eef"] = {"dtype": "float32", "shape": (7,), "names": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]}

    for camera in config["camera_names"]:
        shape = tuple(cache[f"data/{camera}"].shape[1:])
        features[f"observation.images.{camera}"] = {
            "dtype": "image", "shape": shape, "names": ["height", "width", "channels"]
        }

    dataset = LeRobotDataset.create(
        repo_id=config["repo_id"],
        root=output,
        fps=config["fps"],
        robot_type="arx_x5_right_arm",
        features=features,
        use_videos=False,
        image_writer_threads=8,
    )

    # 官方 split 保留每项任务最后的轨迹；因此把原验证轨迹放在末尾。
    ordered_names = split["train"] + split["val"]
    mapping = []
    train_values = {"observation.state": [], "action": []}
    intervals = []
    output_start = 0

    for episode_index, name in enumerate(ordered_names):
        start, stop = bounds[name]
        qpos = cache["data/qpos"][start:stop]
        action = cache["data/action"][start:stop]
        eef = cache["data/eef"][start:stop] if "source_eef" in features else None
        timestamps = cache["data/timestamp"][start:stop]
        identities = cache["meta/source_frame_indices"][start:stop]

        assert np.isfinite(qpos).all() and np.isfinite(action).all()
        assert (np.diff(timestamps) > 0).all(), f"{name} 时间不递增"
        intervals.extend(np.diff(timestamps).tolist())

        if name in split["train"]:
            train_values["observation.state"].append(qpos)
            train_values["action"].append(action)

        # 分块读取源图片，避免每一帧都重复解压同一 Zarr 块。
        for block_start in range(start, stop, 16):
            block_stop = min(block_start + 16, stop)
            images = {
                camera: cache[f"data/{camera}"][block_start:block_stop]
                for camera in config["camera_names"]
            }

            for offset in range(block_stop - block_start):
                local = block_start + offset - start
                frame = {
                    "observation.state": qpos[local],
                    "action": action[local],
                    "source_timestamp": np.array([timestamps[local]], dtype=np.float64),
                    "source_frame_index": np.array([identities[local]], dtype=np.int64),
                    "task": config["task"],
                }

                if eef is not None:
                    frame["source_eef"] = eef[local]

                for camera in config["camera_names"]:
                    frame[f"observation.images.{camera}"] = images[camera][offset]

                dataset.add_frame(frame)

        dataset.save_episode()
        mapping.append({
            "episode_index": episode_index,
            "original_episode": name,
            "split": "train" if name in split["train"] else "val",
            "source_start": start,
            "source_stop": stop,
            "dataset_start": output_start,
            "frames": stop - start,
        })
        output_start += stop - start
        print(f"转换 {episode_index + 1}/{len(names)}：{name}，{stop-start} 帧", flush=True)

    dataset.finalize()

    # 官方默认统计覆盖全库；替换关节和动作统计，严格只拟合训练集。
    stats = load_stats(output)
    for key, parts in train_values.items():
        values = np.concatenate(parts).astype(np.float64)
        stats[key] = {
            "mean": values.mean(axis=0),
            "std": values.std(axis=0),
            "min": values.min(axis=0),
            "max": values.max(axis=0),
            "q01": np.quantile(values, 0.01, axis=0),
            "q99": np.quantile(values, 0.99, axis=0),
            "count": np.array([len(values)]),
        }
    write_stats(stats, output)

    # 重新用官方读取器检查低维全量及每条轨迹的代表图像。
    reader = LeRobotDataset(config["repo_id"], root=output, return_uint8=True)
    image_checks = 0
    for item in mapping:
        lo, hi = item["source_start"], item["source_stop"]
        out = item["dataset_start"]
        n = item["frames"]

        # 原始列直接读取，避免 Torch 默认 float32 转换损失绝对时间戳精度。
        table = reader.hf_dataset.select_columns([
            "observation.state", "action", "source_timestamp", "source_frame_index"
        ]).with_format(None).select(range(out, out + n))
        for stored_key, source_key in [("observation.state", "qpos"), ("action", "action"),
                                       ("source_timestamp", "timestamp")]:
            actual = np.asarray(table[stored_key]).reshape(n, -1)
            expected = np.asarray(cache[f"data/{source_key}"][lo:hi]).reshape(n, -1)
            np.testing.assert_array_equal(actual, expected)

        if "source_eef" in features:
            stored_eef = reader.hf_dataset.select_columns(["source_eef"]).with_format(None).select(range(out, out + n))
            np.testing.assert_array_equal(np.asarray(stored_eef["source_eef"]), cache["data/eef"][lo:hi])

        actual_ids = np.asarray(table["source_frame_index"]).reshape(-1)
        np.testing.assert_array_equal(actual_ids, cache["meta/source_frame_indices"][lo:hi])

        for local in sorted({0, n // 2, n - 1}):
            row = reader[out + local]
            for camera in config["camera_names"]:
                actual = row[f"observation.images.{camera}"].permute(1, 2, 0).numpy()
                # 官方图片读取器返回 [0,1] float；return_uint8 目前只作用于视频。
                if actual.dtype != np.uint8:
                    actual = np.rint(actual * 255).astype(np.uint8)
                np.testing.assert_array_equal(actual, cache[f"data/{camera}"][lo + local])
                image_checks += 1

    report = {
        "source_zarr": str(source), "dataset_root": str(output),
        "repo_id": config["repo_id"], "task": config["task"],
        "frames": output_start, "train_episodes": len(split["train"]),
        "val_episodes": len(split["val"]), "episodes": mapping,
        "normalization": "MEAN_STD, fitted on unique training frames only",
        "timestamp_semantics": "LeRobot timestamp=frame_index/fps; original absolute seconds preserved in source_timestamp. No interpolation or frame removal.",
        "original_interval_ms_p0_p50_p95_p100": (np.quantile(intervals, [0, .5, .95, 1]) * 1000).tolist(),
        "all_low_dim_and_source_ids_exact": True,
        "representative_rgb_pixel_checks": image_checks,
        "observation_action_alignment": "observation[t] -> action[t:t+32], current row included",
        "validation_32_step_windows": sum(max(0, x["frames"] - 31) for x in mapping if x["split"] == "val"),
        "validation_8_step_windows": sum(x["frames"] - 7 for x in mapping if x["split"] == "val"),
    }
    (output / "conversion_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"转换与核对完成：{output_start} 帧；验证 8 步窗口 {report['validation_8_step_windows']}", flush=True)
