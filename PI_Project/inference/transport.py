"""两端共用的WebSocket/msgpack协议，不依赖模型或ROS。

图像使用无损PNG字节；状态和动作用数值数组传输，禁止pickle。
PolicyClient只负责连接和请求，机器人运动由robot_client.py单独负责。
"""
import math
import time

import msgpack
import numpy as np

PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 8 * 1024 * 1024


def _encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "fiu" or value.nbytes > MAX_MESSAGE_BYTES:
            raise ValueError("仅支持有界数值数组")
        return {"__array__": True, "dtype": value.dtype.str,
                "shape": list(value.shape), "data": value.tobytes()}
    raise TypeError(type(value).__name__)


def _decode(value):
    if value.get("__array__") is not True:
        return value
    dtype = np.dtype(value["dtype"])
    shape = value["shape"]
    if dtype.kind not in "fiu" or len(shape) > 4 or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("不支持的数组类型或形状")
    size = math.prod(shape) * dtype.itemsize
    if size > MAX_MESSAGE_BYTES or len(value["data"]) != size:
        raise ValueError("数组字节数与形状不符")
    return np.frombuffer(value["data"], dtype=dtype).reshape(shape).copy()


def pack(message):
    return msgpack.packb(message, default=_encode, use_bin_type=True)


def unpack(payload):
    if len(payload) > MAX_MESSAGE_BYTES:
        raise ValueError("消息过大")
    return msgpack.unpackb(payload, object_hook=_decode, raw=False)


class PolicyClient:
    """同步推理连接；在独立工作线程调用predict，不占用30Hz发令循环。

    url默认走SSH隧道。网络失败直接上报，不自动重连并恢复机器人运动。
    """
    def __init__(self, url="ws://127.0.0.1:10093", timeout=15.0):
        from websockets.sync.client import connect
        self.timeout = timeout
        self.ws = connect(url, open_timeout=timeout, max_size=MAX_MESSAGE_BYTES,
                          close_timeout=2, compression=None, proxy=None)
        try:
            self.metadata = self._receive()
        except Exception:
            self.close()
            raise
        if self.metadata.get("protocol_version") != PROTOCOL_VERSION:
            self.close()
            raise ValueError("两端协议版本不同")

    def _receive(self):
        response = unpack(self.ws.recv(timeout=self.timeout))
        if response.get("status") != "ok":
            raise RuntimeError(response.get("error", "服务端请求失败"))
        return response["data"]

    def predict(self, observation, request_id, seed=42, noise_mode="fixed"):
        start = time.perf_counter()
        payload = pack({"type": "predict", "request_id": request_id,
                        "observation": observation, "seed": seed,
                        "noise_mode": noise_mode})
        packed = time.perf_counter()
        self.ws.send(payload)
        raw = self.ws.recv(timeout=self.timeout)
        received = time.perf_counter()
        response = unpack(raw)
        if response.get("status") != "ok":
            raise RuntimeError(response.get("error", "服务端请求失败"))
        result = response["data"]
        if result["request_id"] != request_id:
            raise RuntimeError("响应不属于当前请求")
        finished = time.perf_counter()
        result["round_trip_s"] = finished - start
        result["client_timing_s"] = {
            "request_pack": packed - start,
            "send_receive": received - packed,
            "response_unpack": finished - received,
        }
        # 两端各自测量持续时间，不相减两台机器的绝对时钟。
        # 此剩余量还包含服务端响应打包、发送和调度开销，不能称为纯网络延迟。
        if "server_timing_s" in result:
            result["client_timing_s"]["transport_residual"] = (
                received - packed - result["server_timing_s"]["request_to_response"])
        return result

    def close(self):
        self.ws.close()
