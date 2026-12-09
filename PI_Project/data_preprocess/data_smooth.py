#!/usr/bin/env python3
"""采集后检测低维候选噪声、修复孤立尖峰并平滑，仅输出低维数据和JSON。

运行：python3 data_smooth.py /数据集或单条轨迹绝对路径
      python3 data_smooth.py /数据路径 --output-dir /输出目录 --no-smooth
      python3 data_smooth.py /数据路径 --joint-windows 51 51 51 51 51 51 --overwrite

默认输出：脚本旁 data_smooth_file/轨迹相对路径/，以及 processing_report.json。
默认处理 action、qpos、eef；其他低维字段和JSON原样保留。
不读取、不检查、不复制RGB或深度图；JSON中的图像路径保持原样。
输出不是完整独立轨迹，需要配合原始轨迹的图像使用；报告记录原图所在轨迹路径。
算法：局部中位数/MAD检测短时尖峰，异常按JSON真实时间插值；
      qpos与关节action逐关节直接平滑，不依赖抖动检测是否命中；
      默认J0..J5全部使用51帧高斯低通，--joint-filter polynomial可改回局部多项式。
      高斯标准差约为窗口长度的1/6，使用真实时间加权，不是重复拟合原台阶。
      eef及其他字段基础平滑11帧，候选连续抖动区域使用15帧窗口。
      不跨大时间缺口或欧拉角跨界。
--joint-windows依次指定J0..J5的奇数窗口；1关闭该关节连续平滑，但仍修复候选尖峰。
双臂可传6个数（左右共用）或12个数（先左6维、后右6维），均不含夹爪。
夹爪默认完全保留原值；--smooth-gripper 可开启夹爪修复和平滑。
尖峰/无效值帧比例超过 --max-bad-ratio 或异常无法可靠插值时，整条轨迹不输出。
连续抖动单独统计，不计入默认5%的尖峰剔除门槛，避免连续噪声被直接整条丢弃。
--reject-noisy：发现任何候选异常就剔除整条轨迹，不进行修复。

不删除单帧、不重采样、不转换单位；原始文件只读。已有输出默认不覆盖，
加 --overwrite 可更新输出中的低维文件和JSON，不删除或复制任何图像。
候选尖峰和阈值不等于硬件故障判断；真实接触动作也可能快速变化，应检查报告。
离线平滑会修改标签/观测，不能保证提高训练性能；eef不重新计算FK，qvel不重新求导。
强滤波会削弱快速动作、改变过渡时刻附近的数值；必须检查报告里的逐关节修改幅度。
依赖：Python 3.10+、numpy，不需要ROS。
参考：github.com/AxisAIOrg/AxisDataCleaning（局部多项式平滑及前后量化比较）；
连续抖动判据为本程序的可配置启发式，不宣称是该项目或DP官方算法。
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "DP_Project_My_True/code/data_check/data_smooth_file"
# 所有阈值使用采集原始单位；关节/姿态为rad，位置为米，夹爪单位不作假设。
MIN_SPIKE = {"joint": 0.08, "position": 0.01, "angle": 0.08, "gripper": 0.5, "other": 0.5}


def read_episode(source, fields):
    """仅读取JSON和低维数组；不访问图像文件。"""
    manifest = json.loads((source / "episode.json").read_text(encoding="utf-8"))
    frames = manifest["frames"]
    times = np.asarray([frame["timestamp"] for frame in frames], dtype=np.float64)
    if len(times) < 3 or times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("至少需要3帧，JSON时间戳必须有限且严格递增")
    if manifest.get("frame_count", len(times)) != len(times):
        raise ValueError("JSON frame_count与frames长度不一致")
    times -= times[0]

    low_path = Path(manifest.get("files", {}).get("low_dim", "low_dim.npz"))
    if low_path.is_absolute() or ".." in low_path.parts:
        raise ValueError(f"低维文件路径必须位于轨迹文件夹内：{low_path}")
    if not (source / low_path).is_file():
        raise ValueError(f"缺少低维文件：{low_path}")

    with np.load(source / low_path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    for name, array in arrays.items():
        if array.ndim and array.shape[0] != len(times):
            raise ValueError(f"{name}帧数与JSON不一致：{array.shape}")
    selected = [name for name in fields if name in arrays]
    if not selected:
        raise ValueError("未找到指定的低维处理字段")

    return manifest, times, arrays, low_path, selected


def field_layout(name, dimensions, action_kind, args):
    """返回每一维的最小尖峰阈值、夹爪下标和欧拉角下标。"""
    floors = np.full(dimensions, args.other_threshold)
    grippers, angles = [], []
    if dimensions not in (6, 7, 14):
        return floors, grippers, angles
    kind = "joint" if name == "qpos" else "eef" if name == "eef" else action_kind if name == "action" else "other"
    if kind not in ("joint", "eef"):
        return floors, grippers, angles
    for dimension in range(dimensions):
        local = dimension % 7
        if local == 6:
            grippers.append(dimension)
            floors[dimension] = args.gripper_threshold
        elif kind == "joint":
            floors[dimension] = args.joint_threshold
        elif local < 3:
            floors[dimension] = args.position_threshold
        else:
            angles.append(dimension)
            floors[dimension] = args.angle_threshold
    return floors, grippers, angles


def split_segments(times, values, angles):
    """不跨超过中位间隔3倍的时间缺口，也不跨欧拉角±pi跳转。"""
    boundaries = np.diff(times) > 3 * np.median(np.diff(times))
    if angles:
        boundaries |= np.any(np.abs(np.diff(values[:, angles], axis=0)) > np.pi, axis=1)
    return np.split(np.arange(len(times)), np.flatnonzero(boundaries) + 1)


def detect_spikes(values, floors, window, sigma):
    """检测1到window//2帧的跳变后返回；持续阶跃不单凭幅度判为尖峰。"""
    bad = ~np.isfinite(values)
    candidates = np.zeros(values.shape, dtype=bool)
    deviations = np.zeros(values.shape)
    half = window // 2
    for i in range(1, len(values) - 1):
        local = values[max(0, i-half):min(len(values), i+half+1)]
        for j in range(values.shape[1]):
            sample = local[:, j]
            sample = sample[np.isfinite(sample)]
            if len(sample) < 3 or not np.isfinite(values[i, j]):
                continue
            median = np.median(sample)
            deviation = abs(values[i, j] - median)
            threshold = max(floors[j], sigma * 1.4826 * np.median(np.abs(sample - median)))
            candidates[i, j] = deviation > threshold
            deviations[i, j] = deviation

    for j in range(values.shape[1]):
        indices = np.flatnonzero(candidates[:, j])
        for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            if len(run) == 0 or len(run) > half:
                continue
            left, right = run[0]-1, run[-1]+1
            if left < 0 or right >= len(values) or not np.isfinite(values[[left, right], j]).all():
                continue
            endpoints_close = abs(values[left, j]-values[right, j]) <= max(floors[j], deviations[run, j].max()*0.5)
            if endpoints_close:
                bad[run, j] = True
    return bad


def smooth_segment(times, values, window, grippers, smooth_gripper):
    """用局部真实时间拟合二次多项式；限制在局部数值范围内，保留两端值。"""
    result = values.copy()
    if window < 3 or len(times) < window:
        return result
    columns = [j for j in range(values.shape[1]) if smooth_gripper or j not in grippers]
    if not columns:
        return result
    for i in range(1, len(times)-1):
        start = min(max(0, i-window//2), len(times)-window)
        local_times = times[start:start+window] - times[i]
        local_times /= np.max(np.abs(local_times))
        design = np.column_stack([np.ones(window), local_times, local_times**2])
        local_values = values[start:start+window, columns]
        coefficients = np.linalg.lstsq(design, local_values, rcond=None)[0]
        result[i, columns] = np.clip(coefficients[0], local_values.min(axis=0), local_values.max(axis=0))
    return result


def detect_jitter(values, trend, floors, window, scale, grippers, smooth_gripper):
    """反复变向+总变差较大+趋势残差超阈值；仅是连续抖动候选，不等于真实故障。"""
    mask = np.zeros(values.shape, dtype=bool)
    if len(values) < window:
        return mask
    for j in range(values.shape[1]):
        if j in grippers and not smooth_gripper:
            continue
        threshold = floors[j] * scale
        for i in range(1, len(values)-1):
            start = min(max(0, i-window//2), len(values)-window)
            local = values[start:start+window, j]
            # 在去趋势后的残差上检查变向，避免正常运动斜率掩盖叠加的小幅抖动。
            residual = local-trend[start:start+window, j]
            changes = np.diff(residual)
            # 忽略远小于检测幅度的浮点/量化起伏。
            signs = np.sign(changes[np.abs(changes) > threshold*0.1])
            reversals = np.count_nonzero(signs[1:] != signs[:-1])
            variation = np.abs(changes).sum()
            net_change = abs(residual[-1]-residual[0])
            mask[i, j] = (
                reversals >= 3
                and variation > 2*max(net_change, threshold)
                and np.sqrt(np.mean(residual**2)) > threshold
            )
    return mask


def gaussian_segment(times, values, window):
    """对单个时间片段做高斯低通；真实时间加权、线性镜像边界，不重采样。"""
    if window == 1 or len(times) < 3:
        return values.copy()
    half = min(window//2, len(times)-1)
    sigma_seconds = half * np.median(np.diff(times)) / 3.0
    extended_times = np.concatenate([
        2*times[0]-times[1:half+1][::-1], times,
        2*times[-1]-times[-half-1:-1][::-1],
    ])
    extended_values = np.concatenate([
        2*values[0]-values[1:half+1][::-1], values,
        2*values[-1]-values[-half-1:-1][::-1],
    ])
    result = np.empty_like(values)
    for i in range(len(times)):
        local_times = extended_times[i:i+2*half+1]-times[i]
        weights = np.exp(-0.5*(local_times/sigma_seconds)**2)
        weights /= weights.sum()
        result[i] = weights @ extended_values[i:i+2*half+1]
    # 防止边界延拓产生原始范围外的新目标，首末目标保持不变。
    result = np.clip(result, values.min(axis=0), values.max(axis=0))
    result[[0, -1]] = values[[0, -1]]
    return result


def process_field(name, array, times, kind, args):
    """返回处理结果、异常帧掩码及统计；保持数组形状和dtype。"""
    if array.ndim != 2 or array.dtype.kind != "f":
        raise ValueError(f"{name}必须是浮点二维数组，实际为{array.shape}/{array.dtype}")
    values = array.astype(np.float64)
    floors, grippers, angles = field_layout(name, values.shape[1], kind, args)
    joint_windows = {}
    if (name == "qpos" or (name == "action" and kind == "joint")) and values.shape[1] in (6, 7, 14):
        columns = [j for j in range(values.shape[1]) if j % 7 < 6]
        windows = args.joint_windows
        if len(windows) == 12 and len(columns) != 12:
            raise ValueError("单臂轨迹的joint-windows应传6个数，不是12个")
        joint_windows = {j: windows[i % len(windows)] for i, j in enumerate(columns)}
    segments = split_segments(times, values, angles)
    result = values.copy()
    bad = np.zeros(values.shape, dtype=bool)
    jitter = np.zeros(values.shape, dtype=bool)
    for indices in segments:
        local = values[indices]
        local_bad = detect_spikes(local, floors, args.spike_window, args.sigma)
        if grippers and not args.smooth_gripper:
            if not np.isfinite(local[:, grippers]).all():
                raise ValueError(f"{name}夹爪含非有限值；默认保留夹爪，未自动猜测其目标")
            local_bad[:, grippers] = False
        bad[indices] = local_bad
        repaired = local.copy()
        for j in range(values.shape[1]):
            keep = ~local_bad[:, j]
            if not np.any(~keep):
                continue
            # 不外推首尾异常，不跨长串缺失值猜测轨迹。
            if keep.sum() < 2 or not keep[0] or not keep[-1]:
                raise ValueError(f"{name}第{j}维异常位于片段端点或有效值不足，无法可靠插值")
            runs = np.split(np.flatnonzero(~keep), np.flatnonzero(np.diff(np.flatnonzero(~keep)) > 1) + 1)
            if max(map(len, runs)) > args.spike_window // 2:
                raise ValueError(f"{name}第{j}维连续异常过长，不进行插值")
            repaired[~keep, j] = np.interp(times[indices][~keep], times[indices][keep], local[keep, j])
        trend = smooth_segment(
            times[indices], repaired, args.jitter_window, grippers, args.smooth_gripper
        )
        local_jitter = detect_jitter(
            repaired, trend, floors, args.jitter_window, args.jitter_threshold_scale,
            grippers, args.smooth_gripper,
        )
        jitter[indices] = local_jitter
        if args.no_smooth:
            result[indices] = repaired
        elif joint_windows:
            # 每个关节直接滤波，不混合关节，也不依赖异常检测命中。
            smoothed = repaired.copy()
            for j, window in joint_windows.items():
                if args.joint_filter == "gaussian":
                    smoothed[:, j] = gaussian_segment(times[indices], repaired[:, j:j+1], window)[:, 0]
                else:
                    smoothed[:, j] = smooth_segment(
                        times[indices], repaired[:, j:j+1], window, [], True
                    )[:, 0]
            if args.smooth_gripper and grippers:
                smoothed[:, grippers] = smooth_segment(
                    times[indices], repaired[:, grippers], args.smooth_window, [], True
                )
            result[indices] = smoothed
        else:
            smoothed = smooth_segment(times[indices], repaired, args.smooth_window, grippers, args.smooth_gripper)
            if not args.no_jitter_filter and local_jitter.any():
                # 候选区域边界渐变融合，避免在两种滤波结果之间硬切换产生新跳变。
                weights = np.column_stack([
                    np.convolve(local_jitter[:, j].astype(float), [0.25, 0.5, 0.25], mode="same")
                    for j in range(values.shape[1])
                ])
                smoothed += weights * (trend-smoothed)
            result[indices] = smoothed

    cast = result.astype(array.dtype)
    if not np.isfinite(cast).all():
        raise ValueError(f"{name}处理后仍有非有限值")
    finite = np.isfinite(values)
    changes = np.abs(cast.astype(np.float64)[finite] - values[finite])
    stats = {
        "candidate_points": int(bad.sum()),
        "candidate_frame_indices": np.flatnonzero(bad.any(axis=1)).tolist(),
        "candidate_jitter_points": int(jitter.sum()),
        "candidate_jitter_frame_indices": np.flatnonzero(jitter.any(axis=1)).tolist(),
        "jitter_filter_applied": bool(jitter.any() and not args.no_smooth and not args.no_jitter_filter and not joint_windows),
        "joint_windows_by_dimension": {str(j): window for j, window in joint_windows.items()},
        "joint_filter": args.joint_filter if joint_windows and not args.no_smooth else None,
        "smoothing_mode": "disabled" if args.no_smooth else "per_joint_window" if joint_windows else "adaptive",
        "changed_points": int(np.count_nonzero(cast != array)),
        "max_change_raw_unit": float(changes.max(initial=0)),
        "gripper_smoothed": bool(args.smooth_gripper and grippers and not args.no_smooth),
    }
    # 单位沿用原始逐维单位；二阶差分RMS是粗糙度指标，不是噪声真值或物理加速度。
    metrics = {"roughness_before": [], "roughness_after": [], "max_change_by_dimension": [], "changed_points_by_dimension": []}
    for j in range(values.shape[1]):
        before = np.concatenate([np.diff(values[ids, j], n=2) for ids in segments])
        after = np.concatenate([np.diff(result[ids, j], n=2) for ids in segments])
        metrics["roughness_before"].append(float(np.sqrt(np.mean(before[np.isfinite(before)]**2))) if np.isfinite(before).any() else None)
        metrics["roughness_after"].append(float(np.sqrt(np.mean(after**2))) if len(after) else None)
        valid = np.isfinite(values[:, j])
        metrics["max_change_by_dimension"].append(float(np.max(np.abs(cast[valid, j]-values[valid, j]), initial=0)))
        metrics["changed_points_by_dimension"].append(int(np.count_nonzero(cast[:, j] != array[:, j])))
    stats.update(metrics)
    return cast, bad.any(axis=1), stats


def process_episode(source, destination, args):
    """全部检查完成后再写临时副本，成功才重命名为正式轨迹目录。"""
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() and not args.overwrite:
        raise FileExistsError(f"输出已存在，未覆盖：{destination}；更新结果请加--overwrite或使用新输出目录")
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("输入输出轨迹目录不能重叠")
    manifest, times, arrays, low_path, selected = read_episode(source, args.fields)
    kind = manifest.get("action_kind", manifest.get("config", {}).get("action_kind", "unknown"))
    report = {
        "source": str(source), "output": str(destination),
        "frame_count": len(times), "fields": {}, "images_copied": False,
        "image_source_episode": str(source),
        "image_note": "JSON图像路径保持原样；输出不含图像，需要配合原始轨迹使用",
    }
    bad_frames = np.zeros(len(times), dtype=bool)
    for name in selected:
        arrays[name], mask, report["fields"][name] = process_field(name, arrays[name], times, kind, args)
        bad_frames |= mask
    report["candidate_frame_count"] = int(bad_frames.sum())
    report["candidate_frame_ratio"] = float(bad_frames.mean())
    jitter_frames = sorted({i for info in report["fields"].values() for i in info["candidate_jitter_frame_indices"]})
    report["candidate_jitter_frame_count"] = len(jitter_frames)
    report["missing_fields"] = [name for name in args.fields if name not in arrays]
    if bad_frames.mean() > args.max_bad_ratio or (args.reject_noisy and (bad_frames.any() or jitter_frames)):
        report.update(status="rejected", reason="候选异常比例超限或启用了reject-noisy；整条剔除，未删除单帧")
        return report

    # 只输出JSON和低维NPZ，不遍历、复制或链接图像目录。
    required = sum(array.nbytes for array in arrays.values()) + (source / "episode.json").stat().st_size
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < required + 1024**3:
        raise OSError("输出磁盘剩余空间不足（含1GiB余量），未复制轨迹")
    with tempfile.TemporaryDirectory(prefix=".data_smooth_", dir=destination.parent) as temporary:
        staging = Path(temporary) / "episode"
        staging.mkdir()
        shutil.copy2(source / "episode.json", staging / "episode.json")
        (staging / low_path).parent.mkdir(parents=True, exist_ok=True)
        with (staging / low_path).open("wb") as file:
            np.savez(file, **arrays)
        if destination.exists():
            # 显式覆盖仅更新低维和JSON；已有图像或其他文件不删除。
            (destination / low_path).parent.mkdir(parents=True, exist_ok=True)
            (staging / low_path).replace(destination / low_path)
            (staging / "episode.json").replace(destination / "episode.json")
        else:
            staging.rename(destination)
    report["status"] = "processed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_path", type=Path, help="单条轨迹或数据集文件夹，递归查找episode.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fields", nargs="+", default=["action", "qpos", "eef"], choices=["action", "qpos", "eef", "qvel", "effort"])
    parser.add_argument("--spike-window", type=int, default=11, help="候选尖峰检测窗口，奇数帧，默认11")
    parser.add_argument("--smooth-window", type=int, default=11, help="eef等字段的二次多项式平滑窗口，奇数帧，默认11")
    parser.add_argument("--joint-filter", choices=["gaussian", "polynomial"], default="gaussian", help="关节滤波：gaussian高斯低通（默认），polynomial局部二次多项式")
    parser.add_argument("--joint-windows", type=int, nargs="+", default=[51]*6,
                        help="J0..J5各自的奇数窗口，默认全部51帧；1关闭该关节连续平滑。双臂也可传12个数")
    parser.add_argument("--jitter-window", type=int, default=15, help="连续抖动检测和修复窗口，奇数帧，默认15；越长平滑越强")
    parser.add_argument("--jitter-threshold-scale", type=float, default=0.15, help="连续抖动幅度门槛=对应尖峰阈值×此系数，默认0.15")
    parser.add_argument("--no-jitter-filter", action="store_true", help="关闭候选抖动区域额外滤波；不影响joint-windows指定的逐关节平滑")
    parser.add_argument("--sigma", type=float, default=6.0, help="MAD标准差倍数，默认6")
    for name, default in MIN_SPIKE.items():
        parser.add_argument(f"--{name}-threshold", type=float, default=default, help=f"{name}最小尖峰幅度，原始单位，默认{default}")
    parser.add_argument("--max-bad-ratio", type=float, default=0.05, help="整条轨迹候选异常帧比例上限，默认0.05")
    parser.add_argument("--reject-noisy", action="store_true", help="有候选异常就整条剔除")
    parser.add_argument("--no-smooth", action="store_true", help="仅检测并修复候选异常，不进行连续平滑")
    parser.add_argument("--smooth-gripper", action="store_true", help="同时平滑夹爪，默认关闭")
    parser.add_argument("--overwrite", action="store_true", help="更新已有输出中的低维NPZ和JSON，不修改原始数据、不删除已有图像")
    args = parser.parse_args()
    if len(args.joint_windows) not in (6, 12) or any(w < 1 or w % 2 == 0 for w in args.joint_windows):
        parser.error("joint-windows需要6或12个正奇数；1表示关闭该关节连续平滑")
    if any(window < 3 or window % 2 == 0 for window in (args.spike_window, args.smooth_window, args.jitter_window)):
        parser.error("窗口必须是至少3帧的奇数")
    if args.jitter_window < 5:
        parser.error("jitter-window至少5帧，才能检查多次变向")
    if args.jitter_window < args.smooth_window:
        parser.error("jitter-window不能小于smooth-window")
    thresholds = [getattr(args, name+"_threshold") for name in MIN_SPIKE]
    if not all(np.isfinite(x) and x > 0 for x in thresholds + [args.sigma, args.jitter_threshold_scale]):
        parser.error("阈值和sigma必须是正的有限数")
    if not np.isfinite(args.max_bad_ratio) or not 0 <= args.max_bad_ratio <= 1:
        parser.error("max-bad-ratio必须在[0,1]内")
    root, output = args.data_path.expanduser().resolve(), args.output_dir.expanduser().resolve()
    if not root.is_dir() or root == output:
        parser.error("输入必须是存在的目录，且不能等于输出目录")
    episodes = [root] if (root / "episode.json").is_file() else sorted(
        path.parent for path in root.rglob("episode.json") if not path.is_relative_to(output)
    )
    if not episodes:
        parser.error("未找到episode.json")
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for source in episodes:
        relative = Path(root.name) if source == root else source.relative_to(root)
        try:
            result = process_episode(source, output / relative, args)
        except (OSError, ValueError, TypeError, KeyError, BadZipFile) as error:
            result = {"source": str(source), "status": "failed", "reason": str(error)}
        reports.append(result)
        print(f"[{result['status']}] {source.name}：" + result.get("reason", f"候选尖峰帧 {result.get('candidate_frame_count', 0)}，连续抖动候选帧 {result.get('candidate_jitter_frame_count', 0)}"), flush=True)
        if result["status"] == "processed":
            for field, info in result["fields"].items():
                if info["smoothing_mode"] != "per_joint_window":
                    continue
                details = [f"维度{j}:窗口{window}帧/修改{info['changed_points_by_dimension'][int(j)]}点"
                           for j, window in info["joint_windows_by_dimension"].items()]
                print(f"  [已执行连续滤波] {field}，{info['joint_filter']}：" + "；".join(details), flush=True)
        # 逐条更新报告；中断时已成功输出的轨迹仍有对应记录。
        report_path = output / "processing_report.json"
        content = {"settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, "episodes": reports}
        temporary_report = report_path.with_suffix(".json.tmp")
        temporary_report.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_report.replace(report_path)
    counts = {status: sum(r["status"] == status for r in reports) for status in ("processed", "rejected", "failed")}
    print(f"完成：{counts}；报告：{output / 'processing_report.json'}")
    return int(counts["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
