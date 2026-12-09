# ARX / LeRobot π0 两机推理

服务器：`/home/wjb/PI_Project/inference`，原项目`.venv`。
机器人：`/home/arx/wjb/PI_Project/inference`，`/home/arx/wjb/DP_Project/.venv`。

默认使用10000步权重、固定噪声seed42，机器人默认只读preview。当前模型离线前8步最大误差7.17°，尚未达到2°验收；完成通信测试不代表能成功完成任务。

## 1. 架构与来源

参考[inu-uni/iffyuan-XArm-Toolkit](https://github.com/inu-uni/iffyuan-XArm-Toolkit/tree/7a7136297aa6cd2ac5cc55d752ff0a56e28b301a)的Server/Client分离和WebSocket＋msgpack通信。参考版本：main，commit `7a7136297aa6cd2ac5cc55d752ff0a56e28b301a`。

我们的实现使用项目现有官方LeRobot π0，不安装参考项目的OpenPI/XArm环境，不使用其末端增量或0～1夹爪映射。

```text
ARX ROS2双相机/右臂状态
    ↓ robot_client.py：单步观测、RGB、240×320、无损PNG
    ↓ transport.py：WebSocket＋msgpack，经SSH隧道
server.py → policy_backend.py：官方LeRobot π0＋检查点处理器
    ↓ [32,7]绝对目标（6关节rad＋夹爪原始单位）
机器人：过滤过期位置 → 30Hz队列 → /arm_cmd_r（mode=5）
```

文件职责：`policy_backend.py`只管模型；`transport.py`只管通信；`robot_client.py`管ROS和调度；`server.py`提供服务。增加其他模型可用`--backend package.module:Class`，类构造参数是args，并实现`metadata`与`predict(observation, seed)`。模型动作语义不同时，必须同时适配机器人动作解释，不可只换权重路径。

## 2. 启动服务器

```bash
cd /home/wjb/PI_Project/inference
bash run_server.sh \
  --checkpoint /home/wjb/PI_Project/runs/pi0_expert_combined_smooth32/checkpoints/010000/pretrained_model \
  --device cuda:0
```

严格加载所有参数，失败则退出。默认10步官方flow-matching推理，不是DP的DDIM。读取检查点训练设置中的TF32/cuDNN设置。启动用合成输入预热一次，结果丢弃；服务端完全没有机器人控制接口。

默认仅监听`127.0.0.1:10093`。不要重复启动占用同一端口；部署验证时启动的后台进程号保存在`runtime/server.pid`，日志在`runtime/server.log`。停止该服务可用：

```bash
kill -TERM "$(cat /home/wjb/PI_Project/inference/runtime/server.pid)"
```

正式训练仍保持暂停；推理服务不会修改训练权重。
恢复原3卡训练前，应先停止推理服务，避免与cuda:0争用显存。

## 3. 机器人建立隧道

机器人上运行，交互输入训练服务器SSH密码：

```bash
cd /home/arx/wjb/PI_Project/inference
bash open_tunnel.sh
```

隧道后台运行，将机器人`127.0.0.1:10093`转发到训练服务器同名端口。密码不保存在代码、配置和日志中。缓存的服务器主机密钥与控制socket保存在本目录`runtime/`。

停止隧道：

```bash
ssh -S /home/arx/wjb/PI_Project/inference/runtime/tunnel.sock -O exit <服务器用户名>@<服务器地址>
```

## 4. 先只读预览

先按原有流程启动ARX驱动和相机。`run_robot.sh`只source现有ROS Jazzy与X5工作空间，不会启动驱动或控制机器人。

本机驱动实测使用`ROS_DOMAIN_ID=137`。启动脚本在没有外部设置时默认137，避免SSH会话落入默认域0；如果现场更换通信域，用`ROS_DOMAIN_ID=新值 bash run_robot.sh ...`覆盖，不修改驱动。

```bash
cd /home/arx/wjb/PI_Project/inference
bash run_robot.sh preview --noise-mode fixed --seed 42 --max-chunks 3 --max-seconds 20
```

preview只创建订阅者，不创建控制发布者，不归位、不升降、不改变夹爪。它也会模拟动作检查：跳变超限时记入`unsafe_preview_targets`并继续只读收集；相同情况下execute立即停止。输入过旧、网络失败或非有限输出仍会停止preview。不要为通过检查直接放大execute阈值，需要先核对起始姿态与观测。

固定噪声：每次请求使用同一个seed生成相同初始噪声，不是复用旧观测或旧动作。随机噪声：`--noise-mode random`，每次请求用不同的有效seed，并记入日志；相同基准seed与相同请求顺序可复现该序列。它与训练评估的逐原始帧派生种子定义不同。

### 独立的first模式：同步推理，只取第0步

```bash
# 只读预览，不创建控制发布者
bash run_robot.sh preview --strategy first --noise-mode fixed --seed 42 --max-chunks 3
# 真实运动，由操作者明确运行；本次开发没有运行此命令
bash run_robot.sh execute --strategy first --noise-mode fixed --seed 42 --max-seconds 10
```

当前训练是`obs[t] → action[t:t+32]`，且`n_obs_steps=1`。`actions[0]`对应当前记录的动作标签`action[t]`，不是下一行标签`action[t+1]`，也不是旧DP两步观测时的切片下标1。标签是采集控制线程缓存的从臂绝对目标，其物理生成时刻没有逐条记录，不能称为严格同步的新未来命令。

first循环顺序为“取观测→同步请求推理→取actions[0]→检查并发布一次→下一轮”。不等待机械臂到位；也不重复发送旧命令。驱动收到上一目标后可能继续运动，已到达则可能保持。ROS接收线程仍更新缓存，但推理期间没有后台动作块执行线程。

| 项目 | first | queue（原默认模式） |
| --- | --- | --- |
| 取哪些动作 | 每次完整预测第0行 | 按本机目标时刻选择仍可执行的行 |
| 动作绝对执行时间 | 不安排 | anchor+k/30 |
| 延迟后跳过前几行 | 不做 | 做 |
| 输入陈旧检查 | 关闭，不因接收年龄或推理后年龄拒绝结果 | 有接收年龄检查及过期动作删除 |
| 推理时继续发旧动作块 | 不做 | 有队列独立发令 |
| 等待机械臂到位 | 不等待 | 不等待 |
| 实际发令频率 | 由观测处理＋网络＋推理耗时决定，不承诺30Hz | 队列非空时按30Hz发令 |

first的`--max-sensor-age`、`--plan-steps`、`--replan-steps`不参与调度。它仍要求各路至少收到消息，并保留数值/动作跳变/夹爪检查；关闭陈旧检查意味着驱动停止更新后也可能使用缓存，日志会记录结果返回时的观测年龄但不据此拒绝。

first没有“动作过期”的处理概念。单次网络请求仍受`--network-timeout`限制（默认15秒）；超时/断线则停止程序的新输出、不自动重试、不执行剩余31行、不自动归位或失能。驱动可能继续追踪最后目标。`--max-seconds`在每轮开始前检查，不会因为请求过程中超过运行时长就丢弃已返回的第0行；遇到网络阻塞时可超过该时长，直到请求返回或网络超时。

原队列模式可明确指定`--strategy queue`，默认行为不变。两种策略的preview都不会发控制命令。

first模式已用真实ROS观测完成3次只读验证：选中下标均为0，没有安排目标执行时间，没有过期删除或保持命令；往返含推理356～406ms，结果返回时观测年龄377～445ms仅记录、不拒绝。实际发布数0、模拟数3、跳变超限数0。日志位于`runs/deploy_20261114_174030_021094/`及`runtime/first_mode_verification.log`。这不等于已经验证真实运动。

## 5. 真机执行（由操作者明确运行）

确认当前姿态、任务布置与训练条件匹配后，操作者可执行：

```bash
cd /home/arx/wjb/PI_Project/inference
bash run_robot.sh execute --noise-mode fixed --seed 42 --max-seconds 10
```

只对右臂发送mode=5绝对关节目标，左右臂顺序不交换，关节目标不做累加。夹爪维度6保持采集原始单位，命令范围默认[-3.4,0]，超范围裁剪计数写入summary。首次目标与实际反馈比较，后续目标与上一条命令比较；默认单步关节目标变化超过3°或夹爪超过0.3原始单位就停止，不偷偷平滑或忽略跳变。

程序没有自动归位、底座升降或自动失能步骤。退出只关闭本程序通信；驱动可能继续跟踪最后一个目标，停止发布不是硬件急停。旧DP程序或其他遥操作控制发布者应先退出，避免同时向右臂发令。

## 6. 时间和动作队列

- ROS回调使用机器人主机`time.monotonic()`记录接收时间，消息头时间另存诊断。
- 单步参考时间取两相机最新接收时刻的较大值，各数据源选择不晚于参考点的最后记录。默认接收年龄上限0.3秒。
- 输出第k行对应参考时刻`anchor+k/30`。采用训练的当前行起始标签，不擅自延后一帧。
- 所有执行时刻均在机器人时钟上计算，不要求服务器与机器人系统时间同步。服务器只报告推理耗时，机器人独立记录往返耗时。
- 模型推理使用独立线程，主线程按30Hz发令。默认每8个控制周期请求新计划；剩余队列不足以覆盖最近往返延迟时提前请求。
- 默认最多使用完整32步作为远程延迟缓冲，绝不是承诺执行每次预测全部32步。`--plan-steps 8`可限制只用前8步，但总延迟达到约0.267秒时可能完全无可用动作。
- 新计划仅替换其覆盖的未来；已经执行的动作会出队，已经过期的动作会删除。不会把旧动作重新从第0行开始压缩播放。
- 初始无计划时不发令；运行中队列短暂缺口继续发送最后目标。计划末尾过去0.2秒仍无新动作则停止。网络超时或状态过旧也停止。
- 尚未使用RTC或跨块平滑。固定噪声和队列不能保证模型输出连续，真正的块间跳变会被目标变化检查拒绝。

## 7. 预处理与训练保持一致

| 阶段 | 处理 |
| --- | --- |
| ROS图像 | CvBridge按消息encoding转RGB，读取camera_h与camera_r |
| 机器人图像 | 直接缩放240×320：缩小INTER_AREA，任一方向放大INTER_LINEAR |
| 传输 | 无损PNG；OpenCV编码前RGB→BGR，服务器Pillow解码后为RGB |
| 服务端张量 | HWC→CHW、float32、除255、batch=1 |
| 官方模型处理器 | 使用所选权重附带state/action mean/std；仅处理一次 |
| π0内部视觉 | 官方保持比例补边到224、[-1,1]；不使用DP裁剪/ImageNet标准化 |
| 输出 | 官方反归一化一次，返回[32,7]绝对目标 |

训练的qpos经过用户指定的双向59帧平滑；在线输入为真实最新反馈，无法使用未来数据复现这种双向平滑。本实现不伪造未来反馈，也未另加未训练过的滤波。该训练/部署分布差异仍需后续实机评估，不能声称已消除。

## 8. 日志和验证

每次机器人运行在`runs/deploy_时间/`输出：

- `events.jsonl`：完整预测、qpos、各路接收/消息头时间、实际噪声种子、往返耗时、保留下标、实际/模拟/保持命令。
- `summary.json`：停止原因、推理次数、发令次数、过期动作数、夹爪裁剪数。网络异常不自动重连恢复运动。

无需ROS的测试：

```bash
# 两端均可运行：数值传输、队列和动作检查
python -B verify.py self-test
# 机器人：经过真实SSH网络测试固定噪声复现及随机seed变化，不创建ROS节点
/home/arx/wjb/DP_Project/.venv/bin/python -B verify.py network
# 服务器：先独立构建模型做批量大小隔离，并保存batch1回归基准（首次需数分钟）
/home/wjb/PI_Project/.venv/bin/python -B verify.py batch-parity --device cuda:1
# 再核对WebSocket服务，包括同batch1基准和固定噪声重放
/home/wjb/PI_Project/.venv/bin/python -B verify.py offline
```

实测同batch8时适配器与旧评估三组预测逐值相同；batch1相对batch8的最大关节差分别为0.689°、0.250°、0.104°。离线验证以独立加载模型的batch1输出核对WebSocket服务，并同时记录相对旧batch8的差异，不放宽阈值假装逐值相同。测试后端`server.py --backend echo`只返回当前qpos副本，客户端禁止对它使用execute。

## 9. 依赖与扩展

传输依赖只有`websockets`与`msgpack`，版本见requirements.txt。服务器继续使用项目已有LeRobot/torch环境，机器人使用指定venv和ROS工作空间。不要给机器人安装完整π0模型，GPU推理只在服务器发生。

参数均可在`--help`查看。更换相同7维绝对关节格式的π0权重只需服务器`--checkpoint`；更换动作语义、输入历史或相机配置时，需要同时修改对应模型和机器人适配层，并重新验证。

## 10. 本次实际验证（2026-11-14）

- 两端协议、过期删除、计划衔接与跳变拒绝测试通过；RGB→PNG→Pillow逐像素一致。
- 严格加载10000步权重通过；适配器batch8与历史评估的3组预测逐值相同。
- WebSocket服务与独立加载模型的batch1基准，3组预测逐值相同；相同输入固定噪声重复差为0。证据在服务器`runtime/{batch_parity,offline_verification}.json`。
- 机器人实际相机与状态预览3次完成，往返含推理354～406ms，保留下标分别13～31、13～31、12～31；模拟23次动作，实际右臂发布0次。
- 预览记录2次超过3°的候选跳变，execute遇到同类目标会立即停止。初始候选最大变化约5.37°；另一处为静态观测下重新规划的候选差异，不能当作真实运动已经抖动的证据。
- 首次收不到ROS数据已定位为SSH会话缺少ROS_DOMAIN_ID=137，并在新启动脚本内修正；没有修改原驱动或.bashrc。
- 机器人证据：`runtime/preview_verification.log`和`runs/deploy_20261114_172416_828999/`。没有运行execute，没有发送归位、升降、夹爪或失能命令。

当前完成的是代码实现、离线一致性和只读链路验证；尚未完成真实运动、任务成功率或闭环稳定性验证。

## first 模式分段计时

仅测量，不修改模型、输入、种子或动作选择。机器人端执行只读测量：

```bash
cd /home/arx/wjb/PI_Project/inference
bash run_robot.sh preview --strategy first --noise-mode fixed --seed 42 --max-chunks 33 --max-seconds 120
```

`events.jsonl` 的每个 prediction 包含 `timing_s`（秒）；`summary.json` 的 `timing` 是毫秒中位数/P95，剔除最初3次后统计后续30次。少于4次没有稳定阶段汇总。

| 字段 | 测量范围 |
|---|---|
| client_preprocess_total | 机器人端选取观测、图像解码、缩放和PNG编码等 |
| image_decode_resize / image_png_encode | 两路图像对应处理耗时之和 |
| round_trip | 请求打包开始到响应解包完成，包含服务器处理 |
| server_image_decode_and_tensor | PNG解码、转NCHW float32并除255 |
| server_noise_prepare | 同一算法生成噪声并传GPU，同步结束 |
| server_official_preprocess | 官方处理器，包括文本处理、归一化及设备传输 |
| server_model_wall | predict_action_chunk整段墙钟耗时，CUDA同步后结束；包括模型内视觉处理 |
| server_model_gpu_event | 上述模型区间CUDA流的事件时间，包含期间流等待，非纯kernel忙碌时间 |
| server_postprocess_and_to_cpu | 官方反归一化与结果回CPU |
| server_request_to_response | 服务器收到完整消息后至响应打包前的总处理耗时 |
| transport_residual | send_receive减server_request_to_response；还含响应打包、发送及调度，不是纯网络延迟 |
| observation_to_result | 本轮开始选观测至收到结果，未包含后续动作检查、日志或下发 |

GPU事件耗时包含在模型/服务器/往返耗时内，不能重复相加。各端只测自身持续时间，不要求服务器与机器人系统时钟同步。同步操作会带来少量计时开销，当前数据用于定位瓶颈。通信剩余量无法分解为单向上传、下载时间。

## first 可选目标插值

默认关闭；增加 `--interpolate` 后，对所选目标逐个插值。默认 `--action-steps 1` 只使用 `actions[0]`，六个关节与夹爪均在原始单位下插值。

```bash
bash run_robot.sh preview --strategy first --interpolate \
  --interpolation-duration 0.3 --interpolation-hz 30 \
  --noise-mode fixed --seed 42 --max-joint-step-deg 8 --max-chunks 3 --max-seconds 10
```

实机测试时由操作者将 `preview` 改为 `execute`；这会产生真实运动。不加 `--interpolate` 就保持原来的first模式。

- `--interpolation-duration`：每个目标的过渡时长，默认0.3秒。
- `--interpolation-hz`：中间目标的名义发送频率，默认30Hz，非模型推理频率、非硬实时保证。
- 第一次从推理返回后的实际反馈出发，后续从上一条已发送目标出发，保持命令位置连续。不会等待实际反馈到达目标。
- 先检查完整模型目标，再生成中间点；原有8°等阈值由命令行决定，程序默认仍为3°，没有自动放宽。
- 使用五次时间缩放 `s(u)=10u³−15u⁴+6u⁵`，目标 `q=q0+s(u)*(q1-q0)`。两端规划速度、加速度为零；是位置目标轨迹的性质，不是实体运动保证。峰值规划速度为 `1.875*abs(q1-q0)/duration`；时长参数不是独立的硬速度上限。
- 插值发完后才取下一份观测和推理。没有后台发令线程、旧动作块或预测过期过滤；0.3秒插值会额外占用约0.3秒，推理更新预计从约2.7Hz降至约1.5Hz。推理期间没有新的插值命令，硬件仍由底层驱动跟随上一目标。
- 插值仅缓和目标切换，不能修正错误预测；每段两端为零速度，也不能保证整场任务不停顿。不会强行赶在总运行时长结束时跳到终点；Ctrl+C仅关闭通信。
- `events.jsonl`增加 `interpolation_segment`、`interpolation_end`，command/simulate中增加 `interpolated` 和 `interpolation_fraction`。中间点均标记其模型来源下标0；原始32步预测仍单独保存。原分段推理计时不包含随后插值等待。

参考：
- DP官方的[轨迹插值器](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/common/pose_trajectory_interpolator.py)：位置线性插值与姿态Slerp。参考连接目标的思路，没有复制其UR控制器或声称五次插值是DP原配置。
- ROS官方的[关节轨迹插值说明](https://github.com/ros-controls/ros2_controllers/blob/master/joint_trajectory_controller/doc/trajectory.rst)：五次插值在给定位置、速度、加速度边界条件时保证加速度连续。这里用两端零速度、零加速度构建独立过渡段，并非接入ros2_control。

## first 执行前N步

新增 `--action-steps N`，默认1，当前模型允许1～32。仅用于first；queue仍使用--plan-steps，两者时间定义不同。

```bash
bash run_robot.sh preview --strategy first --action-steps 8 \
  --noise-mode fixed --seed 42 --max-joint-step-deg 8 --max-chunks 2 --max-seconds 10
```

正常流程：获取单步观测 → 预测32步 → 从下标0开始发送前N步 → 下一次观测/推理。模型仍预测32步，GPU计算量没有减少。结果返回后重新开始安排发送，不按旧观测时间过滤前几步；没有后台执行线程。

不加--interpolate：第0步立即发送，后续各步至少间隔约33.3ms（30Hz），不等待实际到位。8步的首尾目标间约7/30=0.233秒，随后开始下一次推理，不额外等待一个周期。运行时长到期或动作超限可中断当前块。

加--interpolate：对所选的每个目标逐段插值。--interpolation-duration是每一段的时长，不是整个N步的时长；8步、每段0.3秒，通常共占约2.4秒，再开始下一次推理。每段两端零速度、零加速度，因此不等同于整条轨迹不停顿。原始目标阈值逐步检查，不会被插值绕过。

prediction事件记录selected_indices；各command/simulate事件的index对应原始预测行。action_block_end记录requested_indices和completed_indices，区别计划选中和实际发完；它表示命令发送完成，不表示实体已经到位。

实机测试由操作者将preview改为execute；这会产生运动。不指定--action-steps即保持原来的单步模式。
