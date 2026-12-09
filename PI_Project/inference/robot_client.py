"""ARX机器人入口：ROS观测 → 远程策略 → 30Hz右臂绝对关节目标。

运行：source ROS和X5工作空间后，用DP_Project/.venv/bin/python执行本文件。
preview默认只订阅、不创建控制发布者；execute才创建/arm_cmd_r发布者。
queue策略用独立推理线程和30Hz时间队列；first策略同步推理后执行前N步（默认1步）。
输出：本目录runs/时间/{events.jsonl,summary.json}，记录完整预测、种子和队列动作。
退出仅关闭通信，不自动归位、夹爪复位、升降或失能；停止发令不等于硬件急停。
"""
import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import queue
import threading
import time

import numpy as np

from transport import PolicyClient

HERE = Path(__file__).resolve().parent
CAMERA_TOPICS = {
    "camera_h": "/camera_h_namespace/camera_h/color/image_rect_raw",
    "camera_r": "/camera_r_namespace/camera_r/color/image_rect_raw",
}
STATE_TOPIC = "/arm_status_r"
COMMAND_TOPIC = "/arm_cmd_r"


class ActionJumpError(ValueError):
    """目标跳变超限：execute停止，preview只记录不会发给机器人的候选。"""


class ARXObservation:
    """仅订阅两路RGB与右臂状态；所有缓存使用本机回调接收单调时钟。

    单步观测参考点取两相机最新接收时间的较大值；每路选不晚于它的最后记录。
    消息头时间只记日志，不假定相机、驱动和服务器时钟已同步。
    """
    def __init__(self, execute=False):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import Image
        from arx5_arm_msg.msg import RobotStatus, RobotCmd
        from cv_bridge import CvBridge

        self.rclpy = rclpy
        # Ctrl+C由主线程统一处理，避免executor线程先关闭ROS而破坏日志收尾。
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("pi0_remote_right_arm")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.history = {name: deque(maxlen=100) for name in [*CAMERA_TOPICS, "right_status"]}
        self.subscriptions = []
        for name, topic in CAMERA_TOPICS.items():
            self.subscriptions.append(self.node.create_subscription(
                Image, topic, lambda msg, key=name: self.store(key, msg), qos_profile_sensor_data))
        self.subscriptions.append(self.node.create_subscription(
            RobotStatus, STATE_TOPIC, lambda msg: self.store("right_status", msg), qos_profile_sensor_data))
        self.command_type = RobotCmd
        self.publisher = self.node.create_publisher(RobotCmd, COMMAND_TOPIC, 5) if execute else None
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def store(self, name, message):
        now = time.monotonic()
        with self.lock:
            self.history[name].append((now, message))

    def feedback(self, max_age):
        with self.lock:
            record = self.history["right_status"][-1] if self.history["right_status"] else None
        if record is None or (max_age is not None and time.monotonic() - record[0] > max_age):
            raise TimeoutError("右臂反馈尚未收到或已过旧")
        return np.asarray(record[1].joint_pos, dtype=np.float32)

    def observe(self, max_age):
        import cv2
        begin = time.perf_counter()
        with self.lock:
            histories = {key: list(values) for key, values in self.history.items()}
        if not all(histories.values()):
            raise TimeoutError("等待双相机和右臂状态")
        anchor = max(histories[name][-1][0] for name in CAMERA_TOPICS)
        records = {}
        for key, history in histories.items():
            eligible = [record for record in history if record[0] <= anchor]
            if not eligible:
                raise TimeoutError("尚无早于相机参考点的状态记录")
            records[key] = eligible[-1]
        if max_age is not None and max(time.monotonic() - record[0] for record in records.values()) > max_age:
            raise TimeoutError("模型输入数据过旧")

        selected_at = time.perf_counter()
        decode_resize_s = encode_s = 0.0
        images = {}
        for name in CAMERA_TOPICS:
            image_start = time.perf_counter()
            rgb = self.bridge.imgmsg_to_cv2(records[name][1], desired_encoding="rgb8")
            height, width = rgb.shape[:2]
            interpolation = cv2.INTER_LINEAR if width < 320 or height < 240 else cv2.INTER_AREA
            rgb = cv2.resize(rgb, (320, 240), interpolation=interpolation)
            resized_at = time.perf_counter()
            # OpenCV编码器按BGR解释输入；先转BGR，PNG被服务器Pillow读取后仍为RGB。
            ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise RuntimeError("PNG编码失败")
            images[name] = encoded.tobytes()
            decode_resize_s += resized_at - image_start
            encode_s += time.perf_counter() - resized_at
        observation = {"images": images,
                       "qpos": np.asarray(records["right_status"][1].joint_pos, dtype=np.float32)}
        diagnostics = {key: {"receive_mono": record[0],
                            "header_ns": record[1].header.stamp.sec * 1_000_000_000
                            + record[1].header.stamp.nanosec} for key, record in records.items()}
        for name in CAMERA_TOPICS:
            diagnostics[name]["encoding"] = records[name][1].encoding
        # 仅附加本机耗时，不修改传给模型的图像、状态或观测选取规则。
        self.observation_timing = {
            "observation_select": selected_at - begin,
            "image_decode_resize": decode_resize_s,
            "image_png_encode": encode_s,
            "client_preprocess_total": time.perf_counter() - begin,
        }
        return observation, anchor, diagnostics

    def publish(self, target):
        if self.publisher is None:
            raise RuntimeError("preview不允许发布控制消息")
        if self.publisher.get_subscription_count() == 0:
            raise RuntimeError("/arm_cmd_r没有接收端，命令未发送")
        message = self.command_type()
        message.mode = 5
        message.joint_pos = [float(x) for x in target[:6]]
        message.gripper = float(target[6])
        self.publisher.publish(message)

    def close(self):
        # 不调用ARXRobotEnv.close()，它可能产生归位和底座动作。
        self.executor.shutdown(timeout_sec=2)
        self.thread.join(timeout=2)
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


class ActionPlan:
    """仅处理本机时间和动作队列；不依赖ROS或模型，可单独验证。"""
    def __init__(self):
        self.items = []
        self.expired = 0

    def replace(self, actions, anchor, now, fps, chunk):
        future = [(anchor + index / fps, action.copy(), chunk, index)
                  for index, action in enumerate(actions) if anchor + index / fps > now]
        self.expired += len(actions) - len(future)
        if future:
            # 新计划只替换自己覆盖的未来，保留它之前仍待执行的旧动作。
            self.items = [item for item in self.items if now < item[0] < future[0][0]] + future
        return [item[3] for item in future]

    def pop_due(self, now):
        due = []
        while self.items and self.items[0][0] <= now:
            due.append(self.items.pop(0))
        self.expired += max(0, len(due) - 1)
        # 一个周期错过多个时刻时只保留最近目标，不连续补发造成瞬时加速。
        return due[-1] if due else None


def validate_target(target, previous, args):
    """动作是绝对值，不累加；越过关节单步阈值即停止，不伪造通过。"""
    target = np.asarray(target, dtype=np.float32).copy()
    if target.shape != (7,) or not np.isfinite(target).all():
        raise ValueError("无效7维动作")
    unclamped_gripper = float(target[6])
    target[6] = np.clip(target[6], *args.gripper_range)
    joint_change = np.abs(np.rad2deg(target[:6] - previous[:6]))
    if joint_change.max() > args.max_joint_step_deg:
        raise ActionJumpError(f"关节单步目标变化超限：{joint_change.round(3).tolist()}度；"
                              f"阈值{args.max_joint_step_deg}度，停止输出")
    if abs(float(target[6] - previous[6])) > args.max_gripper_step:
        raise ActionJumpError("夹爪单步目标变化超限，停止输出")
    return target, unclamped_gripper != float(target[6])



def interpolate_first_target(start, target, duration, hz, deadline):
    """按实际经过时间生成7维绝对目标；yield (进度, 目标数组)。

    start/target：6个关节rad＋夹爪原始单位；duration：过渡秒数；hz：名义发送频率。
    deadline：本机monotonic总运行截止时间。只等待发送时刻，不等待机器人实际到达。
    五次曲线s=10u³−15u⁴＋6u⁵，两端速度、加速度为零；目标始终位于起终点之间。
    """
    started = time.monotonic()
    finished = started + duration
    while time.monotonic() < deadline:
        now = time.monotonic()
        fraction = 1.0 if now >= finished else (now - started) / duration
        blend = fraction ** 3 * (10.0 + fraction * (-15.0 + 6.0 * fraction))
        command = (start + blend * (target - start)).astype(np.float32)
        if fraction >= 1.0:
            command = target.copy()  # 终点精确等于模型目标，不积累浮点误差。
        yield fraction, command
        if fraction >= 1.0:
            return
        # 使用当前时间计算曲线进度；调度落后时不突发补发错过的中间点。
        remaining = min(finished, deadline) - time.monotonic()
        if remaining <= 0:
            continue
        time.sleep(min(1.0 / hz, remaining))


def run_first_step(node, client, args, summary, record):
    """同步策略：取观测→推理→依次执行前N行，默认只执行第0行。

    无动作队列、延迟补偿或陈旧观测拒绝。所选N步发完才开始下一次推理。
    ROS线程仍持续接收数据，但不发控制；插值只等待发送时刻，不等待实际到位。
    网络超时直接交由main停止本程序，绝不自动重试或续发旧动作。
    """
    start = time.monotonic()
    deadline = start + args.max_seconds
    previous = None
    timing_samples = []
    while time.monotonic() < deadline:
        # None明确关闭本模式的接收年龄阈值；仍要求各路至少有一条可组合的记录。
        cycle_start = time.perf_counter()
        observation, anchor, stamps = node.observe(max_age=None)
        observation_timing = node.observation_timing.copy()
        chunk = summary["chunks"] + 1
        result = client.predict(observation, chunk, args.seed, args.noise_mode)
        summary["chunks"] += 1
        actions = result["actions"]
        age_at_result = time.monotonic() - anchor
        timing = {**observation_timing, **result["client_timing_s"],
                  **{"server_" + key: value for key, value in result.get("server_timing_s", {}).items()},
                  "round_trip": result["round_trip_s"],
                  "observation_to_result": time.perf_counter() - cycle_start}
        timing_samples.append(timing)
        record("prediction", strategy="first", chunk=chunk, observation_anchor=anchor,
               timing_s=timing,
               qpos=observation["qpos"].tolist(), source_stamps=stamps,
               actions=actions.tolist(), selected_index=0 if args.action_steps == 1 else None,
               selected_indices=list(range(args.action_steps)), time_alignment="none",
               observation_age_at_result_s=age_at_result,
               effective_seed=result["effective_seed"], round_trip_s=result["round_trip_s"],
               server_inference_s=result["server_inference_s"])

        completed_indices = []
        next_action_time = time.monotonic()
        for index, action in enumerate(actions[:args.action_steps]):
            # 从结果返回后重新开始发送；这里不按旧观测时刻丢弃前几步。
            # 非插值模式相邻目标至少间隔约1/30秒，不等实际到位。
            if not args.interpolate and index > 0:
                wait = min(next_action_time, deadline) - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            if time.monotonic() >= deadline:
                break
            # 训练标签从action[t]开始，单步输入无需DP两步观测的切片偏移。
            # 不因推理耗时改选第k行；也不调用等待关节到位的接口。
            feedback = node.feedback(max_age=None)
            try:
                target, clamped = validate_target(action, feedback if previous is None else previous, args)
            except ActionJumpError as error:
                if args.mode == "execute":
                    raise
                summary["unsafe_preview_targets"] += 1
                record("unsafe_preview_target", chunk=chunk, index=index, reason=str(error))
                print("预览检查未通过（execute会停止）：" + str(error), flush=True)
                target = action.copy()
                before_clamp = float(target[6])
                target[6] = np.clip(target[6], *args.gripper_range)
                clamped = before_clamp != float(target[6])

            # 先检查完整目标，再插值；不能用很多小步绕过模型目标跳变检查。
            if args.interpolate:
                origin = feedback.copy() if previous is None else previous.copy()
                record("interpolation_segment", chunk=chunk, index=index,
                       origin=origin.tolist(), target=target.tolist(),
                       origin_source="feedback" if previous is None else "previous_command",
                       duration_s=args.interpolation_duration, hz=args.interpolation_hz)
                commands = interpolate_first_target(
                    origin, target, args.interpolation_duration, args.interpolation_hz, deadline)
            else:
                commands = [(1.0, target)]

            sent = 0
            last_fraction = None
            for fraction, command in commands:
                if args.mode == "execute":
                    node.publish(command)
                    summary["right_commands"] += 1
                else:
                    summary["simulated_commands"] += 1
                record("command" if args.mode == "execute" else "simulate", strategy="first",
                       chunk=chunk, index=index, target=command.tolist(),
                       feedback=(node.feedback(None) if args.interpolate else feedback).tolist(),
                       interpolated=args.interpolate, interpolation_fraction=fraction)
                previous = command.copy()
                sent += 1
                last_fraction = fraction
            summary["gripper_clamps"] += int(clamped)
            if args.interpolate:
                record("interpolation_end", chunk=chunk, commands=sent,
                       reached_target=last_fraction == 1.0)
                print(f"下标{index}插值：{sent}个中间目标，名义{args.interpolation_hz:g}Hz，"
                      f"过渡{args.interpolation_duration:g}s，终点已发送={last_fraction == 1.0}。", flush=True)
            if last_fraction == 1.0:
                completed_indices.append(index)
            next_action_time = time.monotonic() + 1.0 / 30.0
        record("action_block_end", chunk=chunk,
               requested_indices=list(range(args.action_steps)), completed_indices=completed_indices)
        print(f"chunk={chunk}，完整目标已发送下标={completed_indices}，"
              f"往返含推理={result['round_trip_s']*1000:.1f}ms，"
              f"结果返回时观测年龄={age_at_result*1000:.1f}ms（仅记录，不拒绝）。", flush=True)
        print("分段(ms)：预处理={:.1f}，往返={:.1f}，服务端处理={:.1f}，"
              "模型GPU={:.1f}，传输等剩余={:.1f}".format(
                  timing["client_preprocess_total"] * 1000,
                  timing["round_trip"] * 1000,
                  timing.get("server_request_to_response", float("nan")) * 1000,
                  timing.get("server_model_gpu_event", float("nan")) * 1000,
                  timing.get("transport_residual", float("nan")) * 1000), flush=True)
        if args.max_chunks and summary["chunks"] >= args.max_chunks:
            break

    # 前3次单独保留在events中；汇总只用后续样本，避免启动开销影响判断。
    measured = timing_samples[3:]
    summary["timing"] = {"unit": "ms", "excluded_initial": min(3, len(timing_samples)),
                         "samples": len(measured), "metrics": {}}
    if measured:
        for key in measured[0]:
            values = np.asarray([sample[key] for sample in measured]) * 1000
            summary["timing"]["metrics"][key] = {
                "p50": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preview", "execute"], nargs="?", default="preview")
    parser.add_argument("--strategy", choices=["queue", "first"], default="queue",
                        help="queue=30Hz时间队列；first=同步推理后依次发送前action-steps行")
    parser.add_argument("--action-steps", type=int, default=1,
                        help="仅first：每次执行完整预测的前N步，默认1；非插值时按30Hz依次发送")
    parser.add_argument("--interpolate", action="store_true",
                        help="仅first：依次对所选每个目标进行五次插值，默认关闭")
    parser.add_argument("--interpolation-duration", type=float, default=0.3,
                        help="每次目标过渡时长，秒；会增加一轮同步执行时间")
    parser.add_argument("--interpolation-hz", type=float, default=30.0,
                        help="插值目标名义发送频率Hz，不是模型推理频率")
    parser.add_argument("--url", default="ws://127.0.0.1:10093")
    parser.add_argument("--noise-mode", choices=["fixed", "random"], default="fixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=30)
    parser.add_argument("--max-chunks", type=int, default=0)
    parser.add_argument("--plan-steps", type=int, default=32)
    parser.add_argument("--replan-steps", type=int, default=8)
    parser.add_argument("--max-sensor-age", type=float, default=0.3)
    parser.add_argument("--startup-timeout", type=float, default=15)
    parser.add_argument("--network-timeout", type=float, default=15)
    parser.add_argument("--max-joint-step-deg", type=float, default=3.0)
    parser.add_argument("--max-gripper-step", type=float, default=0.3)
    parser.add_argument("--gripper-range", type=float, nargs=2, default=[-3.4, 0.0])
    parser.add_argument("--output-dir", type=Path, default=HERE / "runs")
    args = parser.parse_args()
    if args.action_steps < 1:
        parser.error("--action-steps必须至少为1")
    if args.strategy != "first" and args.action_steps != 1:
        parser.error("--action-steps仅适用于--strategy first；queue使用--plan-steps")
    if args.interpolate and args.strategy != "first":
        parser.error("--interpolate仅适用于--strategy first")
    interpolation_values = [args.interpolation_duration, args.interpolation_hz]
    if not np.isfinite(interpolation_values).all() or min(interpolation_values) <= 0:
        parser.error("插值时长和频率必须为有限正数")
    if min(args.max_seconds, args.replan_steps, args.plan_steps,
           args.max_sensor_age, args.max_joint_step_deg, args.max_gripper_step) <= 0:
        parser.error("时长、步数、年龄和动作阈值必须为正")

    output = args.output_dir / datetime.now().strftime("deploy_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    events = (output / "events.jsonl").open("w", buffering=1)
    def record(kind, **values):
        events.write(json.dumps({"event": kind, "monotonic": time.monotonic(), **values}) + "\n")

    client = node = None
    stop = threading.Event()
    request = threading.Event()
    responses = queue.Queue(maxsize=1)
    worker = None
    summary = {"mode": args.mode, "strategy": args.strategy, "interpolate": args.interpolate, "action_steps": args.action_steps, "right_commands": 0, "simulated_commands": 0,
               "hold_ticks": 0, "chunks": 0, "gripper_clamps": 0,
               "unsafe_preview_targets": 0, "stop_reason": "completed"}
    plan = ActionPlan()
    try:
        client = PolicyClient(args.url, args.network_timeout)
        metadata = client.metadata
        if (metadata["action_format"] != "absolute_joint_rad_and_raw_gripper"
                or metadata["n_obs_steps"] != 1 or metadata["fps"] != 30):
            raise ValueError("服务器策略与本ARX适配器的动作/观测/频率约定不符")
        if args.strategy == "queue" and args.plan_steps > metadata["horizon"]:
            raise ValueError("计划长度超过模型预测长度")
        if args.strategy == "first" and args.action_steps > metadata["horizon"]:
            raise ValueError("--action-steps超过模型预测长度")
        if args.mode == "execute" and metadata["backend"] == "echo_test_only":
            raise ValueError("echo测试后端不允许execute")
        record("start", metadata=metadata, arguments={k: str(v) if isinstance(v, Path) else v
                                                    for k, v in vars(args).items()})
        node = ARXObservation(execute=args.mode == "execute")
        strategy_text = "30Hz队列" if args.strategy == "queue" else f"同步推理，依次发送前{args.action_steps}步，不等待到位"
        print(f"{args.mode}：单步RGB+原始右臂qpos；{strategy_text}；{args.noise_mode}噪声，seed={args.seed}。", flush=True)
        print(f"日志：{output}；不自动归位、不升降。", flush=True)
        if args.interpolate:
            print(f"first五次插值：{args.interpolation_duration:g}s/{args.interpolation_hz:g}Hz，"
                  "6关节与夹爪一起过渡；所选目标逐段插值，全部发完再推理。", flush=True)
        ready_deadline = time.monotonic() + args.startup_timeout
        while True:
            try:
                node.observe(None if args.strategy == "first" else args.max_sensor_age)
                if args.mode == "execute" and node.publisher.get_subscription_count() == 0:
                    raise TimeoutError("等待右臂控制订阅者")
                break
            except TimeoutError:
                if time.monotonic() >= ready_deadline:
                    raise
                time.sleep(0.02)

        if args.strategy == "first":
            # 此分支不会创建推理工作线程，也不会进入30Hz队列/保持命令循环。
            run_first_step(node, client, args, summary, record)
            return 0

        def infer():
            chunk = 0
            try:
                while not stop.is_set():
                    if not request.wait(0.1):
                        continue
                    request.clear()
                    if stop.is_set():
                        return
                    observation, anchor, stamps = node.observe(args.max_sensor_age)
                    chunk += 1
                    result = client.predict(observation, chunk, args.seed, args.noise_mode)
                    responses.put((result, observation["qpos"], anchor, stamps))
            except Exception as error:
                if not stop.is_set():
                    responses.put(error)

        worker = threading.Thread(target=infer, daemon=True)
        worker.start()
        dt = 1.0 / 30
        start = next_tick = time.monotonic()
        busy = False
        previous = None
        last_plan_end = start + args.network_timeout
        ticks_since_request = 0
        latency_estimate = 0.3

        while time.monotonic() - start < args.max_seconds:
            now = time.monotonic()
            if not responses.empty():
                response = responses.get_nowait()
                if isinstance(response, Exception):
                    raise response
                result, qpos, anchor, stamps = response
                busy = False
                actions = result["actions"][:args.plan_steps]
                kept = plan.replace(actions, anchor, now, 30, result["request_id"])
                latency_estimate = result["round_trip_s"] + 0.02
                summary["chunks"] += 1
                record("prediction", chunk=result["request_id"], observation_anchor=anchor,
                       qpos=qpos.tolist(), source_stamps=stamps, actions=actions.tolist(),
                       kept_indices=kept, effective_seed=result["effective_seed"],
                       round_trip_s=result["round_trip_s"], server_inference_s=result["server_inference_s"])
                print(f"chunk={summary['chunks']}，网络往返含推理={result['round_trip_s']*1000:.1f}ms，"
                      f"GPU服务={result['server_inference_s']*1000:.1f}ms，保留下标={kept}，队列={len(plan.items)}", flush=True)
                if not kept:
                    raise TimeoutError("本次完整动作窗口已过期：网络与推理延迟超过可用预测长度")
                last_plan_end = plan.items[-1][0]
                if args.max_chunks and summary["chunks"] >= args.max_chunks:
                    break

            # 主线程独立30Hz；推理期间继续处理已有动作，不等待网络。
            if now >= next_tick:
                feedback = node.feedback(args.max_sensor_age)
                item = plan.pop_due(now)
                if item is not None:
                    due, action, chunk, index = item
                    try:
                        target, clamped = validate_target(action, feedback if previous is None else previous, args)
                    except ActionJumpError as error:
                        if args.mode == "execute":
                            raise
                        # 只读预览继续收集诊断；execute仍在相同位置立即停止。
                        summary["unsafe_preview_targets"] += 1
                        record("unsafe_preview_target", chunk=chunk, index=index, reason=str(error))
                        print("预览检查未通过（execute会停止）：" + str(error), flush=True)
                        target = action.copy()
                        before_clamp = float(target[6])
                        target[6] = np.clip(target[6], *args.gripper_range)
                        clamped = before_clamp != float(target[6])
                    if args.mode == "execute":
                        node.publish(target)
                        summary["right_commands"] += 1
                    else:
                        summary["simulated_commands"] += 1
                    summary["gripper_clamps"] += int(clamped)
                    record("command" if args.mode == "execute" else "simulate", chunk=chunk,
                           index=index, target_time=due, delay_s=now-due,
                           target=target.tolist(), feedback=feedback.tolist())
                    previous = target
                elif previous is not None:
                    if now > last_plan_end + 0.2:
                        raise TimeoutError("动作队列耗尽超过0.2秒，停止策略输出")
                    if args.mode == "execute":
                        node.publish(previous)
                        summary["right_commands"] += 1
                    summary["hold_ticks"] += 1
                    record("hold_command" if args.mode == "execute" else "hold_simulate",
                           target=previous.tolist(), feedback=feedback.tolist())
                ticks_since_request += 1
                next_tick += dt
                if next_tick < now:
                    next_tick = now + dt

            remaining = plan.items[-1][0] - now if plan.items else 0
            if not busy and (not plan.items or ticks_since_request >= args.replan_steps
                             or remaining <= latency_estimate + 2*dt):
                busy = True
                ticks_since_request = 0
                request.set()
            stop.wait(max(0, min(0.002, next_tick - time.monotonic())))
    except KeyboardInterrupt:
        summary["stop_reason"] = "user_interrupt"
    except Exception as error:
        summary["stop_reason"] = f"{type(error).__name__}: {error}"
        print("停止：" + summary["stop_reason"], flush=True)
    finally:
        stop.set()
        request.set()
        if client is not None:
            client.close()
        if worker is not None:
            worker.join(timeout=3)
        if node is not None:
            node.close()
        summary["expired_actions"] = plan.expired
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        record("stop", **summary)
        events.close()
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        print("仅关闭通信；停止发布不等于硬件急停。", flush=True)
    return 0 if summary["stop_reason"] in ("completed", "user_interrupt") else 1


if __name__ == "__main__":
    raise SystemExit(main())
