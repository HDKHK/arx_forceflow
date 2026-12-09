"""官方训练保存后评估前8步和完整预测窗口，不修改LeRobot源码。

由run.py train调用；复用当前模型，其他rank等待；各预测长度分别记录最佳检查点。
"""
import json
import os
from pathlib import Path

import torch
import yaml

from lerobot.scripts import lerobot_train as official
from evaluate import evaluate


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load(Path(os.environ.get("PI_PROJECT_CONFIG", ROOT / "config.yaml")).read_text())
original_save = official.save_checkpoint
RUN_STATE = {"step": 0, "output_dir": CONFIG["training"]["output_dir"]}


def save_and_evaluate(*args, **kwargs):
    """先保存官方完整续训状态，再在独立验证轨迹上评估生成动作。"""
    original_save(*args, **kwargs)
    step = kwargs["step"]
    RUN_STATE.update(step=step, output_dir=str(kwargs["cfg"].output_dir))
    # 最后一次保存也评估，即使总步数不是评估间隔的整数倍。
    if step % CONFIG["evaluation"]["interval"] and step != kwargs["cfg"].steps:
        return

    accelerator = kwargs["accelerator"]
    accelerator.wait_for_everyone()
    error = [None]
    if accelerator.is_main_process:
        policy = accelerator.unwrap_model(kwargs["policy"])
        was_training = policy.training
        checkpoint = Path(kwargs["checkpoint_dir"]) / "pretrained_model"
        try:
            # 评估不推进训练的CPU/CUDA随机数状态。
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                result = evaluate(CONFIG, checkpoint, None, policy=policy)

            primary = result["steps"]
            scores = {}
            for horizon, values in result["metrics_by_horizon"].items():
                score = max(item["joint_max_deg"] for item in values)
                scores[horizon] = score
                # 保留原8步最佳文件名；32步只记录独立引用，不复制权重。
                filename = "best_action_evaluation.json" if int(horizon) == primary else f"best_action_evaluation_{horizon}.json"
                best_path = Path(kwargs["cfg"].output_dir) / filename
                previous = json.loads(best_path.read_text()) if best_path.exists() else None
                if previous is None or score < previous["joint_max_deg"]:
                    best_path.write_text(json.dumps({
                        "step": step, "checkpoint": str(checkpoint), "evaluation_steps": int(horizon),
                        "validation_windows": values[0]["windows"], "joint_max_deg": score,
                        "selection": "lowest worst joint error across valid windows and all evaluation seeds",
                    }, ensure_ascii=False, indent=2))
            print(f"[action evaluation] step={step}, worst_joint_deg={scores}", flush=True)
        except Exception as exc:
            error[0] = f"动作评估失败：{type(exc).__name__}: {exc}"
        finally:
            policy.train(was_training)
            torch.cuda.empty_cache()

    if torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(error, src=0)
    if error[0]:
        raise RuntimeError(error[0])
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    official.save_checkpoint = save_and_evaluate
    try:
        official.main()
    except BaseException as exc:
        if os.environ.get("RANK", "0") == "0":
            (ROOT / "runs/pipeline_status.json").write_text(json.dumps({
                "stage": "failed", "detail": f"{type(exc).__name__}: {exc}", **RUN_STATE,
            }, ensure_ascii=False, indent=2))
        raise
    else:
        if os.environ.get("RANK", "0") == "0":
            (ROOT / "runs/pipeline_status.json").write_text(json.dumps({
                "stage": "complete", **RUN_STATE,
                "detail": "training and action evaluations completed; inspect metrics for acceptance",
            }, ensure_ascii=False, indent=2))
