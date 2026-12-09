"""服务端模型适配层：输入RGB PNG和原始qpos，输出原始单位绝对关节目标。

LeRobotPi0复用训练时官方处理器，不复用DP的归一化、裁剪或DDIM。
增加其他策略时，实现metadata属性及predict(observation, seed)即可。
"""
import io
import json
import time
from pathlib import Path

import numpy as np

TASK = "Pick up the only strawberry in the box and place it on the plate."


class EchoPolicy:
    """仅用于传输/调度验证：重复原始qpos，绝不代表模型预测。"""
    def __init__(self, args):
        self.metadata = {"backend": "echo_test_only", "horizon": 32, "fps": 30,
                         "action_format": "absolute_joint_rad_and_raw_gripper",
                         "camera_names": ["camera_h", "camera_r"], "n_obs_steps": 1}

    def predict(self, observation, seed):
        return np.repeat(np.asarray(observation["qpos"], dtype=np.float32)[None], 32, axis=0)


class LeRobotPi0:
    """严格加载指定检查点，并用官方pre/post processor进行推理。"""
    def __init__(self, args):
        import torch
        from safetensors.torch import load_file
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy
        from lerobot.policies.factory import make_pre_post_processors

        torch.set_num_threads(8)
        self.torch = torch
        self.device = args.device
        self.task = args.task
        checkpoint = Path(args.checkpoint).resolve()
        training_settings = json.loads((checkpoint / "train_config.json").read_text())
        # FP32视觉层仍受TF32设置影响。使用保存的训练数值设置，避免部署另起一套。
        tf32 = training_settings.get("tf32")
        if tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = tf32
            torch.backends.cudnn.allow_tf32 = tf32
        deterministic = training_settings.get("cudnn_deterministic", False)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
        config = PreTrainedConfig.from_pretrained(checkpoint)
        if config.type != "pi0" or config.n_obs_steps != 1 or config.use_relative_actions:
            raise ValueError("此适配器要求单步观测、绝对动作的LeRobot π0检查点")
        config.gradient_checkpointing = False
        config.compile_model = False
        config.device = "cpu"
        if args.inference_steps is not None:
            config.num_inference_steps = args.inference_steps

        # 不调用会捕获加载异常并返回未加载模型的from_pretrained路径。
        # 严格加载失败必须终止服务，不能带随机初始化权重继续运行。
        print("构建π0并严格加载本地权重，可能需要数分钟……", flush=True)
        self.policy = PI0Policy(config)
        state = load_file(str(checkpoint / "model.safetensors"), device="cpu")
        self.policy.load_state_dict(state, strict=True)
        del state
        config.device = self.device
        self.policy.to(self.device).eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            config, pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )
        self.metadata = {
            "backend": "lerobot_pi0", "checkpoint": str(checkpoint),
            "horizon": config.chunk_size, "fps": 30, "n_obs_steps": 1,
            "camera_names": ["camera_h", "camera_r"], "image_hw": [240, 320],
            "action_format": "absolute_joint_rad_and_raw_gripper",
            "normalization": "checkpoint official MEAN_STD pre/post processors",
            "inference_steps": config.num_inference_steps, "task": self.task,
            "tf32": tf32, "cudnn_deterministic": deterministic,
        }
        print("严格加载通过，进入eval模式。", flush=True)

    def predict(self, observation, seed):
        return self.predict_batch([observation], [seed])[0]

    def predict_timed(self, observation, seed):
        """与predict使用同一计算路径，额外返回本机分段耗时（秒）。"""
        timing = {}
        actions = self.predict_batch([observation], [seed], timing=timing)[0]
        return actions, timing

    def predict_batch(self, observations, seeds, timing=None):
        """同一适配器的批量接口，用于核对训练评估batch8与在线batch1差异。"""
        from PIL import Image
        start = time.perf_counter()
        torch = self.torch
        use_cuda = str(self.device).startswith("cuda")
        batch = {"observation.state": torch.from_numpy(
            np.stack([observation["qpos"] for observation in observations]).astype(np.float32)),
            "task": [observation.get("task", self.task) for observation in observations]}
        for name in self.metadata["camera_names"]:
            frames = []
            for observation in observations:
                with Image.open(io.BytesIO(observation["images"][name])) as image:
                    if image.size != (320, 240) or image.mode != "RGB":
                        raise ValueError("要求240×320 RGB PNG；缩放在机器人端完成")
                    rgb = np.asarray(image).copy()
                frames.append(torch.from_numpy(rgb).permute(2, 0, 1))
            # 与DataLoader collate后的NCHW布局一致，不能保留HWC的channels-last步幅。
            batch["observation.images." + name] = torch.stack(frames).contiguous().float() / 255.0

        decoded = time.perf_counter()
        # fixed每次重建相同CPU噪声；random由服务会话提供不同的有效seed。
        noises = []
        for seed in seeds:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            noises.append(torch.randn(self.policy.config.chunk_size,
                                      self.policy.config.max_action_dim, generator=generator))
        noise = torch.stack(noises).to(self.device)
        if timing is not None and use_cuda:
            torch.cuda.synchronize(self.device)
        noise_ready = time.perf_counter()
        with torch.inference_mode(), torch.autocast(
                device_type=torch.device(self.device).type,
                dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            prepared = self.preprocessor(batch)
            if timing is not None and use_cuda:
                torch.cuda.synchronize(self.device)
            prepared_at = time.perf_counter()

            # CUDA异步执行；事件测GPU时间，同步后的墙钟另计模型整段耗时。
            if timing is not None and use_cuda:
                gpu_start = torch.cuda.Event(enable_timing=True)
                gpu_end = torch.cuda.Event(enable_timing=True)
                with torch.cuda.device(self.device):
                    gpu_start.record()
            normalized = self.policy.predict_action_chunk(prepared, noise=noise)
            if timing is not None and use_cuda:
                with torch.cuda.device(self.device):
                    gpu_end.record()
                gpu_end.synchronize()
            model_end = time.perf_counter()
            actions = self.postprocessor(normalized).float().cpu().numpy()
        finished = time.perf_counter()
        if timing is not None:
            timing.update({
                "image_decode_and_tensor": decoded - start,
                "noise_prepare": noise_ready - decoded,
                "official_preprocess": prepared_at - noise_ready,
                "model_wall": model_end - prepared_at,
                "postprocess_and_to_cpu": finished - model_end,
                "backend_total": finished - start,
            })
            # gpu_event与model_wall重叠，汇总时不能再加到总耗时上。
            if use_cuda:
                timing["model_gpu_event"] = gpu_start.elapsed_time(gpu_end) / 1000.0
        return actions

    def warmup(self):
        """仅用合成输入预热GPU；不接机器人，结果丢弃。"""
        from PIL import Image
        image = io.BytesIO()
        Image.fromarray(np.zeros((240, 320, 3), dtype=np.uint8)).save(image, format="PNG")
        observation = {"qpos": np.zeros(7, np.float32),
                       "images": {name: image.getvalue() for name in self.metadata["camera_names"]}}
        start = time.monotonic()
        self.predict(observation, 42)
        print(f"预热完成：{time.monotonic()-start:.2f}s；输出已丢弃。", flush=True)
