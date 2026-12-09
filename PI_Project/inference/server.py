"""GPU服务器入口：官方LeRobot π0 → WebSocket/msgpack动作服务。

运行：../.venv/bin/python -B server.py --checkpoint .../pretrained_model
默认127.0.0.1:10093，通过SSH隧道访问；服务端完全不接触ROS和机器人。
可用--backend echo验证传输；自定义后端用module:Class，构造参数为args。
"""
import argparse
import asyncio
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent.parent
for name, relative in {
    "HF_HOME": ".runtime/huggingface", "HF_HUB_CACHE": ".runtime/huggingface/hub",
    "HF_DATASETS_CACHE": ".runtime/huggingface/datasets", "HF_LEROBOT_HOME": ".runtime/huggingface/lerobot",
    "XDG_CACHE_HOME": ".runtime/cache", "TORCH_HOME": ".runtime/cache/torch", "TMPDIR": ".runtime/tmp",
}.items():
    os.environ[name] = str(ROOT / relative)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, str(ROOT / "vendor/lerobot/src"))

import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from transport import MAX_MESSAGE_BYTES, PROTOCOL_VERSION, pack, unpack
from policy_backend import TASK, EchoPolicy, LeRobotPi0


async def run_server(args, policy):
    # 只允许一个推理会话，避免多个操作者争用同一GPU、延迟无界堆积。
    active = False

    async def handle(ws):
        nonlocal active
        if active:
            await ws.send(pack({"status": "error", "error": "已有推理会话，请先断开"}))
            await ws.close()
            return
        active = True
        sequence = 0
        try:
            await ws.send(pack({"status": "ok", "data": {
                "protocol_version": PROTOCOL_VERSION, **policy.metadata}}))
            async for raw in ws:
                try:
                    request_start = time.perf_counter()
                    message = unpack(raw)
                    if message.get("type") != "predict":
                        raise ValueError("仅支持predict消息")
                    observation = message["observation"]
                    qpos = np.asarray(observation["qpos"])
                    if qpos.shape != (7,) or not np.isfinite(qpos).all():
                        raise ValueError("qpos必须是7维有限数值，保持采集原始单位")
                    mode = message.get("noise_mode", args.noise_mode)
                    base_seed = int(message.get("seed", args.seed))
                    if mode not in ("fixed", "random") or not 0 <= base_seed < 2**63:
                        raise ValueError("无效噪声模式或种子")
                    effective_seed = (base_seed if mode == "fixed" else
                                      int(np.random.SeedSequence([base_seed, sequence]).generate_state(1, dtype=np.uint64)[0] % np.uint64(2**63)))
                    sequence += 1
                    start = time.monotonic()
                    if hasattr(policy, "predict_timed"):
                        actions, timing = await asyncio.to_thread(
                            policy.predict_timed, observation, effective_seed)
                    else:
                        actions = await asyncio.to_thread(policy.predict, observation, effective_seed)
                        timing = {}
                    elapsed = time.monotonic() - start
                    if actions.shape != (policy.metadata["horizon"], 7) or not np.isfinite(actions).all():
                        raise ValueError("模型输出必须为[horizon,7]有限绝对目标")
                    # 截止响应打包前；网络传输、响应打包和发送不包含在此字段内。
                    timing["request_to_response"] = time.perf_counter() - request_start
                    await ws.send(pack({"status": "ok", "data": {
                        "server_timing_s": timing,
                        "request_id": message["request_id"], "actions": actions,
                        "server_inference_s": elapsed, "effective_seed": effective_seed,
                        "noise_mode": mode}}))
                    print(json.dumps({"request": message["request_id"], "seed": effective_seed,
                                      "inference_s": round(elapsed, 4)}), flush=True)
                except Exception as error:
                    traceback.print_exc()
                    await ws.send(pack({"status": "error", "error": f"{type(error).__name__}: {error}"}))
        except ConnectionClosed:
            pass
        finally:
            active = False

    async with serve(handle, args.host, args.port, compression=None,
                     max_size=MAX_MESSAGE_BYTES, ping_timeout=60):
        print(f"服务就绪：ws://{args.host}:{args.port}；{policy.metadata}", flush=True)
        await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/pi0_expert_combined_smooth32/checkpoints/010000/pretrained_model")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--backend", default="pi0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-mode", choices=["fixed", "random"], default="fixed")
    parser.add_argument("--inference-steps", type=int, default=None)
    parser.add_argument("--task", default=TASK)
    args = parser.parse_args()
    if args.backend in ("pi0", "echo"):
        factory = LeRobotPi0 if args.backend == "pi0" else EchoPolicy
    else:
        module, name = args.backend.split(":", 1)
        factory = getattr(importlib.import_module(module), name)
    policy = factory(args)
    if hasattr(policy, "warmup"):
        policy.warmup()
    try:
        asyncio.run(run_server(args, policy))
    except KeyboardInterrupt:
        print("推理服务已停止。", flush=True)


if __name__ == "__main__":
    main()
