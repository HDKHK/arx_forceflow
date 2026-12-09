"""该脚本读取一批或多批原始 Zarr，先平滑低维数据，再裁剪轨迹首尾，最后合并为一个 Zarr。

调用：
/home/wjb/PI_Project/.venv/bin/python -B \
  /home/wjb/Data/Data_Preprocess/prepare_collections.py \
  --config /home/wjb/PI_Project/config.yaml \
  --joint-filter gaussian \
  --joint-windows 59 59 59 59 59 59 \
  --overwrite

--config说明：以后处理哪个任务，就给这个入口传对应的 --config。比如：/home/wjb/PI_Project/configs/egg_smooth64.yaml 或者 /home/wjb/PI_Project/config.yaml 
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
import zarr


ROOT = Path(__file__).resolve().parents[2] / "PI_Project"


def load_module(path, name):
    """只读导入原处理脚本，复用算法而不调用其命令行入口。"""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--joint-filter", choices=["gaussian"], default="gaussian")
    parser.add_argument("--joint-windows", type=int, nargs=6, default=[59] * 6)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--trim-ratio", type=float, help="首尾静止段删除比例，默认读取配置")
    args = parser.parse_args()
    if any(window < 1 or window % 2 == 0 for window in args.joint_windows):
        parser.error("关节窗口必须是正奇数。")

    config = yaml.safe_load(args.config.read_text())
    setup = config["preparation"]
    trim_ratio = setup["trim_ratio"] if args.trim_ratio is None else args.trim_ratio
    if not 0 < trim_ratio < 1:
        parser.error("trim-ratio必须在0和1之间。")
    if setup["action_kind"] != "joint":
        raise ValueError("此数据处理入口要求绝对关节动作。")
    smoother = load_module(Path(setup["smooth_script"]), "source_data_smooth")
    cutter = load_module(Path(setup["cut_script"]), "source_data_cut")
    smooth_root = Path(setup["smoothed_low_dim_dir"])
    output_path = Path(config["source_zarr"])
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path}已存在，需要--overwrite")

    # 与原平滑脚本的这些CLI参数及其他默认值一致；不启用整轨迹剔除。
    smooth_args = SimpleNamespace(
        joint_filter=args.joint_filter, joint_windows=args.joint_windows,
        spike_window=11, smooth_window=11, jitter_window=15,
        jitter_threshold_scale=0.15, sigma=6.0,
        joint_threshold=0.08, position_threshold=0.01, angle_threshold=0.08,
        gripper_threshold=0.5, other_threshold=0.5,
        no_smooth=False, no_jitter_filter=False, smooth_gripper=False,
    )
    cut_args = SimpleNamespace(
        window_frames=15, joint_tolerance_deg=0.5, gripper_tolerance=0.05,
        min_static_frames=30, head_search_seconds=5.0, trim_ratio=trim_ratio,
    )
    records, split = [], {"train": [], "val": []}
    raw_offset = 0

    for item in setup["sources"]:
        source_dir = Path(item["source_dir"])
        source = zarr.open_group(str(source_dir / "dataset.zarr"), mode="r")
        names = source.attrs["settings"]["episodes"]
        ends = source["meta/episode_ends"][:]
        starts = np.r_[0, ends[:-1]]
        original_split = json.loads((source_dir / "episode_split.json").read_text())
        assert set(original_split["train"]).isdisjoint(original_split["val"])
        assert set(names) == set(original_split["train"] + original_split["val"])

        for name, start, stop in zip(names, starts, ends):
            start, stop = int(start), int(stop)
            unique_name = f"{item['name']}__{name}"
            timestamps = source["data/timestamp"][start:stop]
            arrays = {field: source[f"data/{field}"][start:stop] for field in ("qpos", "action")}
            count = stop - start
            assert timestamps.shape == (count,) and np.all(np.diff(timestamps) > 0)
            assert all(values.shape == (count, 7) for values in arrays.values())

            stats = {}
            for field in ("action", "qpos"):
                before = arrays[field]
                after, bad, stats[field] = smoother.process_field(
                    field, before, timestamps - timestamps[0], setup["action_kind"], smooth_args,
                )
                assert after.shape == before.shape and after.dtype == before.dtype
                np.testing.assert_array_equal(after[:, 6], before[:, 6])
                stats[field]["candidate_frame_ratio"] = float(bad.mean())
                arrays[field] = after

            destination = smooth_root / unique_name
            destination.mkdir(parents=True, exist_ok=True)
            if (destination / "low_dim.npz").exists() and not args.overwrite:
                raise FileExistsError(destination)
            np.savez(destination / "low_dim.npz", **arrays)
            plan = cutter.plan_episode(unique_name, arrays["qpos"], arrays["action"], timestamps, cut_args)
            if plan["kept_frames"] < 32:
                raise ValueError(f"{unique_name}裁剪后不足32帧，停止而不静默丢弃轨迹。")
            membership = "train" if name in original_split["train"] else "val"
            split[membership].append(unique_name)
            records.append({
                "name": unique_name, "collection": item["name"], "original_episode": name,
                "source_dir": str(source_dir), "source_start": start, "source_stop": stop,
                "raw_global_start": raw_offset + start, "smoothed_low_dim": str(destination / "low_dim.npz"),
                "split": membership, "cut": plan, "smoothing": stats,
            })
            save_json(output_dir / "processing_report.json", {
                "stage": "smoothing_and_planning", "episodes": records,
                "parameters": vars(smooth_args), "cut_parameters": vars(cut_args),
            })
            print(f"平滑并计划裁剪 {len(records)}: {unique_name}，{count}→{plan['kept_frames']}帧", flush=True)
        raw_offset += int(ends[-1])

    # 在所有轨迹都成功平滑和规划之后才构建新缓存，不剔除失败轨迹。
    if output_path.exists():
        shutil.rmtree(output_path)
    output = zarr.open_group(str(output_path), mode="w")
    output.attrs.update(ready=False, settings={"episodes": [r["name"] for r in records]},
                        episode_origins={r["name"]: {"collection": r["collection"], "original_episode": r["original_episode"]}
                                         for r in records})
    data = output.create_group("data")
    meta = output.create_group("meta")
    ends = np.cumsum([r["cut"]["kept_frames"] for r in records], dtype=np.int64)
    total = int(ends[-1])
    meta.create_dataset("episode_ends", data=ends)
    meta.create_dataset("source_frame_indices", shape=(total,), dtype="i8", chunks=(4096,))
    meta.create_dataset("source_episode_frame_indices", shape=(total,), dtype="i8", chunks=(4096,))
    first = zarr.open_group(str(Path(records[0]["source_dir"]) / "dataset.zarr"), mode="r")
    fields = list(first["data"].array_keys())
    for field in fields:
        template = first[f"data/{field}"]
        data.create_dataset(field, shape=(total, *template.shape[1:]),
                            chunks=template.chunks, dtype=template.dtype,
                            compressor=template.compressor, filters=template.filters)

    destination_start = 0
    train_values = {"qpos": [], "action": []}
    for number, record in enumerate(records, 1):
        source = zarr.open_group(str(Path(record["source_dir"]) / "dataset.zarr"), mode="r")
        lo, hi = record["cut"]["keep_start"], record["cut"]["keep_stop"]
        count = hi - lo
        with np.load(record["smoothed_low_dim"], allow_pickle=False) as archive:
            smooth = {key: archive[key] for key in ("qpos", "action")}
        for offset in range(0, count, 128):
            size = min(128, count - offset)
            local = slice(lo + offset, lo + offset + size)
            original = slice(record["source_start"] + local.start, record["source_start"] + local.stop)
            dest = slice(destination_start + offset, destination_start + offset + size)
            for field in fields:
                values = smooth[field][local] if field in smooth else source[f"data/{field}"][original]
                output[f"data/{field}"][dest] = values
                np.testing.assert_array_equal(output[f"data/{field}"][dest], values)
            output["meta/source_frame_indices"][dest] = np.arange(
                record["raw_global_start"] + local.start, record["raw_global_start"] + local.stop)
            output["meta/source_episode_frame_indices"][dest] = np.arange(local.start, local.stop)
        if record["split"] == "train":
            for field in train_values:
                train_values[field].append(smooth[field][lo:hi].astype(np.float64))
        record["output_start"], record["output_stop"] = destination_start, destination_start + count
        destination_start += count
        print(f"复制及逐块回读核对 {number}/{len(records)}: {record['name']}", flush=True)

    normalization = {"method": "MEAN_STD", "fit_on": "training_frames_only"}
    for field, parts in train_values.items():
        values = np.concatenate(parts)
        normalization[field] = {"mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
                                "count": len(values)}
    save_json(output_dir / "normalizer.json", normalization)
    save_json(output_dir / "episode_split.json", split)
    assert len(set(split["train"] + split["val"])) == len(records)
    assert len(set(output["meta/source_frame_indices"][:].tolist())) == total
    output.attrs["ready"] = True
    report = {
        "stage": "complete", "raw_frames": raw_offset, "smoothed_frames": raw_offset, "cut_frames": total,
        "episodes": records, "train_episodes": len(split["train"]), "val_episodes": len(split["val"]),
        "parameters": vars(smooth_args), "cut_parameters": vars(cut_args),
        "smoothing_drops_frames": False, "gripper_bitwise_unchanged": True,
        "all_output_fields_readback_exact": True,
        "smoother_sha256": hashlib.sha256(Path(setup["smooth_script"]).read_bytes()).hexdigest(),
        "cutter_sha256": hashlib.sha256(Path(setup["cut_script"]).read_bytes()).hexdigest(),
        "eef_note": "源Zarr未保存eef；重建数据仅包含两种策略使用的字段及时间戳和帧索引。",
        "causality_note": "离线双侧平滑qpos含未来信息；此数据上的评估不等于未经平滑实时观测的部署效果。",
    }
    save_json(output_dir / "processing_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
