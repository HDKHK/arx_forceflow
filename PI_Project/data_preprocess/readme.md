  
















[prepare_collections.py](/home/wjb/Data/Data_Preprocess/prepare_collections.py) 是总入口，依次执行平滑、裁剪和合并。  

[data_smooth.py](/home/wjb/Data/Data_Preprocess/data_smooth.py) 负责平滑低维数据。
[data_cut.py](/home/wjb/Data/Data_Preprocess/data_cut.py) 负责识别静止段和计算裁剪范围。


## data_cut.py数据裁剪原理

1. **识别静止段。** 低维数据平滑后，用 15 帧滑动窗口检查 `qpos`（关节反馈）和 `action`（动作目标）。窗口内两者的各关节变化范围都不超过 0.5°、夹爪变化范围都不超过 0.05（原始单位）时，判定该窗口静止。将连续的静止窗口合并，选取至少 30 帧的静止段。
2. **裁剪首尾。** 在轨迹开头 5 秒内寻找第一个符合条件的静止段，删除该段之前的帧和该段前部。尾部只选取持续到最后一帧的静止段，并删除该段后部。比例由 `preparation.trim_ratio` 配置，例如设为 0.95 时裁掉对应静止段的 95%（帧数向下取整）。
3. **同步截取。** 图像、`qpos`、`action` 和时间戳都使用同一段帧区间 `[keep_start, keep_stop)`，下标从 0 开始，包含起点，不包含终点。每条轨迹的静止段和裁剪边界记录在输出目录的 `processing_report.json` 中。
