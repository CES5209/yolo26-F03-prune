# -*- coding: utf-8 -*-
r"""第 3 步 · 剪枝后微调（F03）：恢复删通道损失的精度。

输入：--input 缺省 artifacts/02_pruned/pruned.pt。
输出：artifacts/03_finetune/（weights/best.pt、metrics.json）。
      冒烟模式（--batches N）只跑 N 个 batch 就停，输出到 artifacts/03_finetune_smoke/。

运行（激活虚拟环境后，在项目根目录执行）：
  python 03_finetune.py --device 0
"""
import argparse
from functools import partial

import torch

from common import (ARTIFACTS, TrainerWithModel, count_params, fused_copy, load_yolo_model,
                    profiler_gflops, protocol_params, resolve_data_yaml, run_training,
                    training_wrapper, validate_checkpoint, write_json)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(ARTIFACTS / "02_pruned" / "pruned.pt"),
                        help="第 2 步输出的 pruned.pt")
    parser.add_argument("--data", help="数据集目录或 data.yaml；缺省用本项目根目录下的 dataset/ 文件夹")
    parser.add_argument("--epochs", type=int, default=50, help="恢复微调轮数（默认 50，可加大如 100）")
    parser.add_argument("--device", default="0", help="CUDA 设备号或 cpu")
    parser.add_argument("--batches", type=int, help="冒烟模式：只跑这么多个 batch 就停")
    return parser.parse_args()


def main():
    args = parse_args()
    model = torch.load(args.input, map_location="cpu", weights_only=False).float().eval()
    params = protocol_params(epochs=args.epochs, device=args.device)
    smoke = args.batches is not None
    out_dir = ARTIFACTS / ("03_finetune_smoke" if smoke else "03_finetune")
    data = resolve_data_yaml(args.data, out_dir)

    print(f"===== 第 3 步 · F03 剪枝后微调（epochs={args.epochs}"
          f"{'，冒烟模式 ' + str(args.batches) + ' 个 batch' if smoke else ''}）=====")
    print(f"输入: {args.input}")
    print(f"数据: {data}")
    use_cuda = args.device != "cpu" and torch.cuda.is_available()
    fused = fused_copy(model).to(torch.device(f"cuda:{args.device}" if use_cuda else "cpu"))
    print(f"params={count_params(fused):,}  GFLOPs={profiler_gflops(fused):.2f}（融合后，真实推理计算量）")

    wrapper = training_wrapper(model)
    checkpoint = run_training(wrapper, out_dir, partial(TrainerWithModel, model_to_train=model),
                              params, data, batches=args.batches)
    trained = load_yolo_model(checkpoint)
    metrics = validate_checkpoint(trained, out_dir, params, data)
    write_json(out_dir / "metrics.json", metrics)

    overall = metrics["overall"]
    print(f"\n验证集 mAP50={overall['map50']:.4f}  mAP50-95={overall['map50_95']:.4f}")
    if smoke:
        print("冒烟测试通过：剪枝后 F03 模型能正常训练、保存、重新加载并验证。")
    else:
        print(f"权重已保存: {checkpoint}\n下一步: 04_evaluate.py（汇总对比稠密 F03 与剪枝 F03）")


if __name__ == "__main__":
    main()
