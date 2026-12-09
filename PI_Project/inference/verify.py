"""只读验证入口：self-test检查协议/队列；offline核对真实检查点预测。

两种模式都不创建ROS节点和控制发布者。
服务器：../.venv/bin/python -B verify.py offline
任一端：python -B verify.py self-test
"""
import argparse
import io
import json
from pathlib import Path
import time

import numpy as np
import yaml

from transport import PolicyClient, pack, unpack
from robot_client import ActionPlan, validate_target, run_first_step, interpolate_first_target


def self_test():
    from types import SimpleNamespace
    source = {"qpos": np.arange(7, dtype=np.float32), "payload": b"png-test"}
    restored = unpack(pack(source))
    assert np.array_equal(restored["qpos"], source["qpos"])
    assert restored["payload"] == source["payload"]
    assert restored["qpos"].dtype == np.float32
    for bad in [np.array([object()], dtype=object)]:
        try:
            pack({"array": bad})
        except ValueError:
            pass
        else:
            raise AssertionError("对象数组未被拒绝")

    plan = ActionPlan()
    actions = np.repeat(np.arange(32, dtype=np.float32)[:, None], 7, axis=1)
    kept = plan.replace(actions, anchor=10, now=10.105, fps=30, chunk=1)
    assert kept[0] == 4 and kept[-1] == 31
    item = plan.pop_due(10.14)
    assert item[3] == 4 and item[2] == 1
    # 新计划从第二个观测时刻开始，对应自己的第0位置，不能拼成旧输出下标。
    newer = plan.replace(actions + 100, anchor=10.2, now=10.31, fps=30, chunk=2)
    assert newer[0] == 4
    assert all(t > 10.31 for t, *_ in plan.items)
    assert len({t for t, *_ in plan.items}) == len(plan.items)
    plan.pop_due(12)
    assert not plan.items

    args = SimpleNamespace(gripper_range=[-3.4, 0], max_joint_step_deg=3, max_gripper_step=.3)
    previous = np.zeros(7, np.float32)
    assert np.array_equal(validate_target(previous, previous, args)[0], previous)
    try:
        validate_target(np.ones(7, np.float32), previous, args)
    except ValueError:
        pass
    else:
        raise AssertionError("大幅动作没有被拒绝")

    # 使用假设备验证first策略，不创建ROS节点、不发送任何真实命令。
    class FakeNode:
        def __init__(self):
            self.commands = []
            self.observation_timing = {"client_preprocess_total": 0.0}

        def observe(self, max_age):
            assert max_age is None
            return {"qpos": np.zeros(7, np.float32)}, time.monotonic() - 10, {}

        def feedback(self, max_age):
            assert max_age is None
            return np.zeros(7, np.float32)

        def publish(self, target):
            self.commands.append(target.copy())

    class FakeClient:
        def __init__(self, node, fail_second=False):
            self.node, self.fail_second, self.requests = node, fail_second, 0

        def predict(self, observation, request_id, seed, noise_mode):
            self.requests += 1
            assert len(self.node.commands) == self.requests - 1
            if self.fail_second and self.requests == 2:
                raise TimeoutError("模拟网络超时")
            actions = np.full((32, 7), 10, np.float32)
            actions[0] = .001
            return {"actions": actions, "effective_seed": seed,
                    "round_trip_s": .01, "server_inference_s": .005, "client_timing_s": {}}

    def new_summary():
        return {"chunks": 0, "right_commands": 0, "simulated_commands": 0,
                "gripper_clamps": 0, "unsafe_preview_targets": 0}

    args.mode, args.max_seconds, args.max_chunks = "execute", 2, 2
    args.seed, args.noise_mode = 42, "fixed"
    args.interpolate = False
    args.action_steps = 1
    args.interpolation_duration, args.interpolation_hz = .3, 30.0
    node = FakeNode()
    summary = new_summary()
    run_first_step(node, FakeClient(node), args, summary, lambda *a, **k: None)
    assert len(node.commands) == 2 and summary["chunks"] == 2
    assert all(np.array_equal(command, np.array([.001]*6 + [0], np.float32)) for command in node.commands)
    node = FakeNode()
    try:
        run_first_step(node, FakeClient(node, fail_second=True), args, new_summary(), lambda *a, **k: None)
    except TimeoutError:
        assert len(node.commands) == 1
    else:
        raise AssertionError("超时未向调用者传播")
    # 用虚拟时钟验证发送节奏与端点，不运行ROS、不移动机器人。
    from unittest.mock import patch
    class Clock:
        def __init__(self):
            self.now = 100.0
        def sleep(self, seconds):
            self.now += seconds

    clock = Clock()
    origin = np.array([0, .1, -.2, .3, -.4, .5, -.1], np.float32)
    target = origin + np.array([.04, -.03, .02, -.01, 0, .01, -.05], np.float32)
    with patch("robot_client.time.monotonic", side_effect=lambda: clock.now), \
            patch("robot_client.time.sleep", side_effect=clock.sleep):
        points = list(interpolate_first_target(origin, target, .3, 30, 101.0))
    fractions, commands = zip(*points)
    commands = np.stack(commands)
    assert np.array_equal(commands[0], origin)
    assert np.array_equal(commands[-1], target)
    assert fractions[-1] == 1.0 and len(commands) >= 9
    assert np.all(commands >= np.minimum(origin, target) - 1e-6)
    assert np.all(commands <= np.maximum(origin, target) + 1e-6)
    assert np.all(np.diff(commands, axis=0) * (target - origin) >= -1e-7)
    assert abs(clock.now - 100.3) < 1e-6

    clock = Clock()
    with patch("robot_client.time.monotonic", side_effect=lambda: clock.now), \
            patch("robot_client.time.sleep", side_effect=clock.sleep):
        shortened = list(interpolate_first_target(origin, target, 1.0, 30, 100.1))
    assert shortened[-1][0] < 1.0  # 总时长截止时不强行跳到终点。

    # 通过真实first分支，确认插值只向第0行过渡，且整段发完才推理下一次。
    class InterpolationClient(FakeClient):
        def predict(self, observation, request_id, seed, noise_mode):
            self.requests += 1
            if self.requests > 1:
                assert np.array_equal(self.node.commands[-1], np.array([.001]*6 + [0], np.float32))
            actions = np.full((32, 7), 10, np.float32)
            actions[0] = .001
            return {"actions": actions, "effective_seed": seed,
                    "round_trip_s": .01, "server_inference_s": .005, "client_timing_s": {}}

    node, clock = FakeNode(), Clock()
    args.interpolate = True
    summary = new_summary()
    with patch("robot_client.time.monotonic", side_effect=lambda: clock.now), \
            patch("robot_client.time.sleep", side_effect=clock.sleep):
        run_first_step(node, InterpolationClient(node), args, summary, lambda *a, **k: None)
    assert summary["chunks"] == 2
    assert len(node.commands) >= 18
    assert np.array_equal(node.commands[-1], np.array([.001]*6 + [0], np.float32))
    assert np.max(np.abs(node.commands)) <= .00101  # 其余31行的10不能被发送。
    # 前N步真实执行顺序和时间间隔；后续推理必须等当前N步发完。
    class BlockClient:
        def __init__(self, node, count):
            self.node, self.count, self.requests = node, count, 0
        def predict(self, observation, request_id, seed, noise_mode):
            assert len(self.node.commands) == self.requests * self.count
            self.requests += 1
            actions = np.full((32, 7), 10, np.float32)
            for index in range(self.count):
                actions[index] = 0
                actions[index, 0] = .001 * (index + 1)
            return {"actions": actions, "effective_seed": seed,
                    "round_trip_s": .01, "server_inference_s": .005, "client_timing_s": {}}

    args.action_steps, args.interpolate = 4, False
    node, clock = FakeNode(), Clock()
    events = []
    with patch("robot_client.time.monotonic", side_effect=lambda: clock.now), \
            patch("robot_client.time.sleep", side_effect=clock.sleep):
        run_first_step(node, BlockClient(node, 4), args, new_summary(),
                       lambda kind, **values: events.append((clock.now, kind, values)))
    commands = [row for row in events if row[1] == "command"]
    assert [row[2]["index"] for row in commands] == [0, 1, 2, 3]*2
    assert len(node.commands) == 8
    for offset in [0, 4]:
        gaps = np.diff([row[0] for row in commands[offset:offset+4]])
        assert np.allclose(gaps, 1/30)
    assert all(np.isclose(node.commands[i][0], .001 * (i%4+1)) for i in range(8))

    # 多步与插值组合：每段终点落到对应模型行，不执行未选中的后续行。
    args.action_steps, args.interpolate = 2, True
    args.max_chunks = 1
    node, clock, events = FakeNode(), Clock(), []
    with patch("robot_client.time.monotonic", side_effect=lambda: clock.now), \
            patch("robot_client.time.sleep", side_effect=clock.sleep):
        run_first_step(node, BlockClient(node, 2), args, new_summary(),
                       lambda kind, **values: events.append((kind, values)))
    assert [row[1]["index"] for row in events if row[0] == "interpolation_segment"] == [0, 1]
    block = next(row[1] for row in events if row[0] == "action_block_end")
    assert block["completed_indices"] == [0, 1]
    assert np.isclose(node.commands[-1][0], .002)

    # 时长到期时停止当前块，不能把剩余目标瞬间补发。
    args.action_steps, args.interpolate, args.max_seconds = 4, False, .05
    node, clock = FakeNode(), Clock()
    with patch("robot_client.time.monotonic", side_effect=lambda: clock.now), \
            patch("robot_client.time.sleep", side_effect=clock.sleep):
        run_first_step(node, BlockClient(node, 4), args, new_summary(), lambda *a, **k: None)
    assert len(node.commands) == 2
    print("通过：first前N步顺序、30Hz间隔、发完再推理、多步插值、到时不补发。")
    print("通过：五次插值端点、范围、不越界、截止时不跳终点、first只插值第0行。")
    print("通过：数值协议、不使用pickle、过期过滤、新旧计划拼接、出队删除、动作跳变拒绝。")
    print("通过：first只取第0行、不拒绝陈旧输入、发完再推理、网络超时不续发。")


def offline(args):
    import zarr
    from PIL import Image
    project = Path(__file__).resolve().parent.parent
    checkpoint = project / "runs/pi0_expert_combined_smooth32/checkpoints/010000"
    data = np.load(checkpoint / "action_evaluation/predictions.npz", allow_pickle=False)
    # 先通过batch-parity证明同批量复现旧评估，再以独立加载模型生成的batch1作服务回归基准。
    reference_path = Path(__file__).resolve().parent / "runtime/batch1_reference.npz"
    reference = np.load(reference_path, allow_pickle=False)
    config = yaml.safe_load((project / "config.yaml").read_text())
    source = zarr.open(config["source_zarr"], mode="r")
    source_ids = source["meta/source_frame_indices"][:]
    position = {int(identity): i for i, identity in enumerate(source_ids)}
    report = []
    client = PolicyClient(args.url, timeout=120)
    try:
        if Path(client.metadata["checkpoint"]).name != "pretrained_model" or "010000" not in client.metadata["checkpoint"]:
            raise ValueError("本离线回归要求服务使用10000步权重")
        for request, sample in enumerate(reference["samples"].tolist(), start=1):
            identity = int(data["source_frame_indices"][0, sample])
            index = position[identity]
            observation = {"qpos": source["data/qpos"][index], "images": {}}
            for name in ("camera_h", "camera_r"):
                rgb = source["data/" + name][index]
                payload = io.BytesIO()
                Image.fromarray(rgb).save(payload, format="PNG")
                observation["images"][name] = payload.getvalue()
                assert np.array_equal(np.asarray(Image.open(io.BytesIO(payload.getvalue()))), rgb)
            # 与原评估相同的逐帧噪声。实际部署fixed默认是裸seed42，并非这个派生seed。
            seed = 42 * 1_000_003 + identity
            start = time.monotonic()
            result = client.predict(observation, request * 2, seed=seed)
            repeat = client.predict(observation, request * 2 + 1, seed=seed)
            actions = result["actions"]
            expected = data["predictions"][0, sample]
            difference = float(np.abs(np.rad2deg(actions[:, :6] - expected[:, :6])).max())
            same_batch_difference = float(np.abs(actions - reference["actions"][request - 1]).max())
            repeated = float(np.abs(actions - repeat["actions"]).max())
            row = {"source_frame_index": identity,
                   "saved_batch8_vs_service_batch1_max_joint_difference_deg": difference,
                   "fixed_seed_repeat_max_raw_difference": repeated,
                   "service_vs_independent_batch1_max_raw_difference": same_batch_difference,
                   "rtt_s": result["round_trip_s"],
                   "server_s": result["server_inference_s"],
                   "elapsed_two_requests_s": time.monotonic() - start}
            report.append(row)
            print(json.dumps(row), flush=True)
            assert same_batch_difference < 1e-5, "服务端与独立相同batch1基准不符"
            assert repeated < 1e-5, "fixed相同输入没有稳定复现"
    finally:
        client.close()
    path = Path(__file__).resolve().parent / "runtime/offline_verification.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("离线回归通过：", path)


def network(args):
    """无ROS测试：通过当前机器的真实网络链路请求两次固定、两次随机推理。"""
    import cv2
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    rgb[:, :, 0] = 231
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    observation = {"qpos": np.zeros(7, np.float32),
                   "images": {name: encoded.tobytes() for name in ("camera_h", "camera_r")}}
    client = PolicyClient(args.url, timeout=30)
    try:
        fixed = [client.predict(observation, i, seed=42) for i in (1, 2)]
        random = [client.predict(observation, i, seed=42, noise_mode="random") for i in (3, 4)]
        assert np.array_equal(fixed[0]["actions"], fixed[1]["actions"])
        assert random[0]["effective_seed"] != random[1]["effective_seed"]
        result = {"metadata": client.metadata,
                  "fixed_repeat_max_difference": float(np.abs(fixed[0]["actions"]-fixed[1]["actions"]).max()),
                  "requests": [{key: row[key] for key in ("request_id", "round_trip_s", "server_inference_s", "effective_seed")}
                               for row in fixed + random]}
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    finally:
        client.close()


def batch_parity(args):
    """离线构建同一个适配器，在独立GPU上检验batch8复现及batch1差异。"""
    # 先由server模块设置项目缓存和官方源码路径；这里不会启动WebSocket服务。
    import server
    import zarr
    from PIL import Image
    from types import SimpleNamespace
    from policy_backend import LeRobotPi0, TASK
    project = Path(__file__).resolve().parent.parent
    checkpoint = project / "runs/pi0_expert_combined_smooth32/checkpoints/010000/pretrained_model"
    saved = np.load(checkpoint.parent / "action_evaluation/predictions.npz", allow_pickle=False)
    config = yaml.safe_load((project / "config.yaml").read_text())
    source = zarr.open(config["source_zarr"], mode="r")
    positions = {int(identity): i for i, identity in enumerate(source["meta/source_frame_indices"][:])}
    model = LeRobotPi0(SimpleNamespace(checkpoint=checkpoint, device=args.device, task=TASK, inference_steps=None))
    results, single_predictions = [], []
    for start in [0, 400, 1000]:
        observations, seeds = [], []
        for sample in range(start, start + 8):
            identity = int(saved["source_frame_indices"][0, sample])
            index = positions[identity]
            observation = {"qpos": source["data/qpos"][index], "images": {}}
            for name in ("camera_h", "camera_r"):
                image = io.BytesIO()
                Image.fromarray(source["data/" + name][index]).save(image, format="PNG")
                observation["images"][name] = image.getvalue()
            observations.append(observation)
            seeds.append(42 * 1_000_003 + identity)
        batch = model.predict_batch(observations, seeds)
        single = model.predict(observations[0], seeds[0])
        single_predictions.append(single)
        expected = saved["predictions"][0, start:start+8]
        row = {"start_sample": start,
               "batch8_vs_saved_max_deg": float(np.abs(np.rad2deg(batch[:, :, :6]-expected[:, :, :6])).max()),
               "batch1_vs_batch8_max_deg": float(np.abs(np.rad2deg(single[:, :6]-batch[0, :, :6])).max()),
               "batch1_vs_saved_max_deg": float(np.abs(np.rad2deg(single[:, :6]-expected[0, :, :6])).max())}
        results.append(row)
        print(json.dumps(row), flush=True)
    path = Path(__file__).resolve().parent / "runtime/batch_parity.json"
    path.write_text(json.dumps(results, indent=2))
    assert max(row["batch8_vs_saved_max_deg"] for row in results) < .1, "同批量未能复现保存预测"
    np.savez_compressed(path.with_name("batch1_reference.npz"),
                        samples=np.array([0, 400, 1000]), actions=np.stack(single_predictions))
    print("批量大小隔离对照完成：", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["self-test", "offline", "network", "batch-parity"])
    parser.add_argument("--url", default="ws://127.0.0.1:10093")
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    {"self-test": lambda: self_test(), "offline": lambda: offline(args),
     "network": lambda: network(args), "batch-parity": lambda: batch_parity(args)}[args.mode]()


if __name__ == "__main__":
    main()
