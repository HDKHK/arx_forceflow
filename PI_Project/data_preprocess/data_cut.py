#!/usr/bin/env python3
"""检测并裁剪轨迹首尾静止段，保持轨迹划分，用裁剪后训练集重新拟合归一化。

入口：/home/wjb/PI_Project/.venv/bin/python -B /home/wjb/Data/Data_Preprocess/data_cut.py
默认输入和输出位于 DP_Project_My_True/code/data_prepare，分别为 data_process_record 和 data_process_record_cut。
静止定义：连续15帧内，qpos/action的每个关节范围均≤0.5°，夹爪范围均≤0.05原始单位。
静止段至少30帧。开头搜索前5秒中的第一段持续静止，跳过此前就位动作，
再删除该静止段前80%；尾部仅检测连接最后一帧的静止段，删除后80%。
Zarr保留原始数值；新normalizer.json供Dataset取样时归一化，避免重复归一化。
输出：dataset.zarr、原划分、归一化参数、逐轨迹裁剪记录及说明。原输入只读。
"""

import argparse
import copy
import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import zarr


def static_ranges(qpos, action, window, joint_tolerance, gripper_tolerance):
    """返回连续静止窗口对应的半开帧区间[(start,stop),...]。"""
    # 两种关节角从rad换算为度，夹爪保持原始单位，不能一起换算。
    signals = np.concatenate([
        np.rad2deg(qpos[:, :6]), np.rad2deg(action[:, :6]),
        qpos[:, 6:7], action[:, 6:7],
    ], axis=1)
    limits = np.array([joint_tolerance] * 12 + [gripper_tolerance] * 2)
    windows = np.lib.stride_tricks.sliding_window_view(signals, window, axis=0)
    static = np.all(np.ptp(windows, axis=-1) <= limits, axis=1)

    indices = np.flatnonzero(static)
    groups = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    return [(int(group[0]), int(group[-1] + window)) for group in groups if len(group)]


def plan_episode(name, qpos, action, timestamps, args):
    """识别首尾静止区间，返回原轨迹坐标下的裁剪边界与诊断值。"""
    count = len(qpos)
    ranges = static_ranges(qpos, action, args.window_frames,
                           args.joint_tolerance_deg, args.gripper_tolerance)
    # 初始短暂就位不当作任务启动，寻找它后面的持续静止等待。
    head = next(((start, stop) for start, stop in ranges
                 if stop - start >= args.min_static_frames
                 and timestamps[start] - timestamps[0] <= args.head_search_seconds), None)
    tail = next(((start, stop) for start, stop in reversed(ranges)
                 if stop == count and stop - start >= args.min_static_frames), None)

    head_start, head_stop = head if head else (0, 0)
    tail_start, tail_stop = tail if tail else (count, count)
    # 半开区间：删头[0,keep_start)，删尾[keep_stop,count)。向下取整保证不多删。
    keep_start = head_start + math.floor((head_stop - head_start) * args.trim_ratio)
    keep_stop = count - math.floor((tail_stop - tail_start) * args.trim_ratio)
    if head and tail and head_stop > tail_start:
        raise ValueError(f'{name}首尾静止段重叠，可能整条均静止，需人工复核。')
    if keep_stop - keep_start < 16:
        raise ValueError(f'{name}裁剪后不足16帧，停止而不丢弃轨迹。')

    return dict(
        episode=name, original_frames=count,
        initial_settling_removed=head_start,
        head_static_start=head_start, head_static_stop=head_stop,
        head_static_frames=head_stop - head_start,
        tail_static_start=tail_start, tail_static_stop=tail_stop,
        tail_static_frames=tail_stop - tail_start,
        keep_start=keep_start, keep_stop=keep_stop,
        removed_head_frames=keep_start, removed_tail_frames=count - keep_stop,
        kept_frames=keep_stop - keep_start,
        head_static_seconds=float(timestamps[head_stop - 1] - timestamps[head_start]) if head else 0.,
        tail_static_seconds=float(timestamps[-1] - timestamps[tail_start]) if tail else 0.,
        kept_duration_seconds=float(timestamps[keep_stop - 1] - timestamps[keep_start]),
    )


def fit_minmax(values):
    """复用data_process.py的min-max及近常量维处理公式。"""
    minimum = values.min(axis=0)
    maximum = values.max(axis=0)
    span = maximum - minimum
    nearly_constant = span < 1e-4
    safe_span = span.copy()
    safe_span[nearly_constant] = 2.0
    scale = 2.0 / safe_span
    offset = -1.0 - minimum * scale
    offset[nearly_constant] = -minimum[nearly_constant]
    return {key: value.tolist() for key, value in dict(
        min=minimum, max=maximum, scale=scale, offset=offset).items()}


def save_json(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    folder = Path(__file__).resolve().parents[2] / "DP_Project_My_True/code/data_prepare"
    parser.add_argument('--source-dir', type=Path, default=folder / 'data_process_record')
    parser.add_argument('--output-dir', type=Path, default=folder / 'data_process_record_cut')
    parser.add_argument('--trim-ratio', type=float, default=0.8)
    parser.add_argument('--window-frames', type=int, default=15)
    parser.add_argument('--min-static-frames', type=int, default=30)
    parser.add_argument('--joint-tolerance-deg', type=float, default=0.5)
    parser.add_argument('--gripper-tolerance', type=float, default=0.05)
    parser.add_argument('--head-search-seconds', type=float, default=5.0)
    parser.add_argument('--plan-only', action='store_true', help='仅输出边界与统计，不生成新Zarr')
    args = parser.parse_args()

    if not 0 < args.trim_ratio < 1:
        parser.error('trim-ratio必须在0和1之间。')
    if args.window_frames < 2 or args.min_static_frames < args.window_frames:
        parser.error('window至少2帧，min-static-frames不能小于window。')
    if min(args.joint_tolerance_deg, args.gripper_tolerance, args.head_search_seconds) <= 0:
        parser.error('检测阈值和头部搜索时间必须大于0。')

    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    source = zarr.open_group(str(source_dir / 'dataset.zarr'), mode='r')
    names = source.attrs['settings']['episodes']
    ends = source['meta/episode_ends'][:]
    starts = np.concatenate(([0], ends[:-1]))
    split = json.loads((source_dir / 'episode_split.json').read_text())
    assert set(split['train']).isdisjoint(split['val'])
    assert set(split['train'] + split['val']) == set(names)
    if output_dir == source_dir:
        raise ValueError('输入输出目录不能相同。')
    if (output_dir / 'dataset.zarr').exists() and not args.plan_only:
        raise FileExistsError('输出Zarr已经存在，不覆盖。换一个output-dir。')

    output_dir.mkdir(parents=True, exist_ok=True)
    plans = []
    for name, start, stop in zip(names, starts, ends):
        qpos = source['data/qpos'][int(start):int(stop)].astype(np.float64)
        action = source['data/action'][int(start):int(stop)].astype(np.float64)
        timestamps = source['data/timestamp'][int(start):int(stop)]
        plans.append(plan_episode(name, qpos, action, timestamps, args))

    with (output_dir / 'cut_plan.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(plans[0]))
        writer.writeheader()
        writer.writerows(plans)
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    summary = dict(settings=settings, source_frames=int(ends[-1]),
                   output_frames=sum(p['kept_frames'] for p in plans),
                   removed_head_frames=sum(p['removed_head_frames'] for p in plans),
                   removed_tail_frames=sum(p['removed_tail_frames'] for p in plans),
                   no_head_static=[p['episode'] for p in plans if not p['head_static_frames']],
                   no_tail_static=[p['episode'] for p in plans if not p['tail_static_frames']],
                   episodes=len(names), train_episodes=len(split['train']), val_episodes=len(split['val']),
                   verification_complete=False)
    save_json(output_dir / 'cut_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.plan_only:
        return

    # 轨迹名称和划分原样复制；只更新拼接后的轨迹终点。
    shutil.copyfile(source_dir / 'episode_split.json', output_dir / 'episode_split.json')
    output = zarr.open_group(str(output_dir / 'dataset.zarr'), mode='w')
    output.attrs.update(copy.deepcopy(dict(source.attrs)))
    output.attrs['ready'] = False
    output.attrs['cut'] = settings
    output.create_group('data')
    output.create_group('meta')
    total = summary['output_frames']
    new_ends = np.cumsum([p['kept_frames'] for p in plans], dtype=np.int64)
    output['meta'].create_dataset('episode_ends', data=new_ends)
    output['meta'].create_dataset('source_frame_indices', shape=(total,), dtype='i8', chunks=(4096,))

    # 复制所有数据字段，原来的数值、dtype、图像尺寸、压缩器均不改变。
    keys = list(source['data'].array_keys())
    for key in keys:
        src = source['data'][key]
        output['data'].create_dataset(key, shape=(total, *src.shape[1:]),
                                     chunks=src.chunks, dtype=src.dtype,
                                     compressor=src.compressor, filters=src.filters)

    destination_start = 0
    for number, (plan, episode_start) in enumerate(zip(plans, starts), 1):
        original_start = int(episode_start) + plan['keep_start']
        length = plan['kept_frames']
        for offset in range(0, length, 64):
            size = min(64, length - offset)
            src_slice = slice(original_start + offset, original_start + offset + size)
            dst_slice = slice(destination_start + offset, destination_start + offset + size)
            for key in keys:
                values = source['data'][key][src_slice]
                output['data'][key][dst_slice] = values
                # 图像和低维逐块回读比较，确认同步切片且未发生数值改变。
                if not np.array_equal(output['data'][key][dst_slice], values):
                    raise RuntimeError(f'{plan["episode"]}/{key}回读不一致。')
            output['meta/source_frame_indices'][dst_slice] = np.arange(src_slice.start, src_slice.stop)
        destination_start += length
        print(f'{number}/{len(plans)} {plan["episode"]}: '
              f'{plan["original_frames"]} → {length}帧；'
              f'保留[{plan["keep_start"]},{plan["keep_stop"]})', flush=True)

    # 必须从新训练集重新计算；验证集不能参与拟合，Zarr本身不写入归一化数值。
    normalizer = dict(data_root=str(output_dir / 'dataset.zarr'),
                      train_episodes=split['train'], method='per_dimension_minmax_to_minus1_plus1')
    new_starts = np.concatenate(([0], new_ends[:-1]))
    for key in ['qpos', 'action']:
        parts = [output['data'][key][int(start):int(stop)].astype(np.float64)
                 for name, start, stop in zip(names, new_starts, new_ends)
                 if name in split['train']]
        train_values = np.concatenate(parts, axis=0)
        normalizer[key] = fit_minmax(train_values)
        scale = np.array(normalizer[key]['scale'])
        shift = np.array(normalizer[key]['offset'])
        restored = ((train_values * scale + shift) - shift) / scale
        assert np.allclose(restored, train_values, atol=1e-10, rtol=0)
    save_json(output_dir / 'normalizer.json', normalizer)
    assert (output_dir / 'episode_split.json').read_bytes() == (source_dir / 'episode_split.json').read_bytes()
    assert int(new_ends[-1]) == destination_start == total
    output.attrs['ready'] = True
    summary['verification_complete'] = True
    summary['all_fields_exactly_match_source_slices'] = True
    summary['split_file_byte_identical'] = True
    save_json(output_dir / 'cut_summary.json', summary)
    explanation = (
        '# 首尾裁剪结果\n\n'
        f'60条轨迹共{summary["source_frames"]}帧，裁剪后{total}帧。'
        f'删头{summary["removed_head_frames"]}帧，删尾{summary["removed_tail_frames"]}帧。\n\n'
        'cut_plan.csv中keep_start/keep_stop为原轨迹零基半开区间；'
        '已移除开头就位及静止段前80%，尾部删除连接末帧的静止段后80%。'
        '静止按15帧局部范围检测：两种关节信号每维≤0.5°，夹爪≤0.05；持续至少30帧。'
        '这是可复核的操作性定义，不等于每个像素或关节严格零变化。\n\n'
        f'未检测到末尾持续静止的轨迹：{summary["no_tail_static"]}；不强行裁剪。\n\n'
        '所有数据字段已逐块回读与原切片完全比较；训练/验证划分文件逐字节一致。'
        '新normalizer只使用裁剪后的训练集。Zarr仍保存未归一化低维数值，Dataset读取时归一化。\n\n'
        '训练时把配置data.zarr_path改为本目录dataset.zarr，重新创建Dataset/DataLoader。'
        '原数据、原配置及旧权重未改；新归一化不能直接配给旧权重。'
        '本程序没有启动训练，也没有证明预测性能已改善。\n'
    )
    (output_dir / '裁剪说明.md').write_text(explanation, encoding='utf-8')
    print('完成：逐块数据核验、划分核验、训练集归一化及反归一化检查通过。', flush=True)


if __name__ == '__main__':
    main()
