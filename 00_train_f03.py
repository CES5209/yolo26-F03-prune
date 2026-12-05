# -*- coding: utf-8 -*-
r"""第 0 步 · 训练稠密 F03：整个剪枝流水线的起点。

- 结构：F03（YOLO26n + L19→PooledViT→L23[P4] + L22→Mamba→L23[P5]）；
- 初始化：官方 yolo26n.pt（SHA-256 校验，缺失时自动下载），见 common.build_f03_initialization；
- 协议：vendor/configs/train.yaml（可用 hparams.yaml 覆盖）+ epochs=100、patience=0。

输出：artifacts/00_f03/weights/best.pt，并复制为 artifacts/f03_dense.pt（后续步骤会自动使用）。
      冒烟模式（--batches N）只跑 N 个 batch 就停，输出到 artifacts/00_f03_smoke/。

运行（激活虚拟环境后，在项目根目录执行）：
  python 00_train_f03.py --device 0
"""
import argparse
import shutil
from functools import partial

from common import (ARTIFACTS, DENSE_F03, TrainerWithModel, build_f03_initialization,
                    load_yolo_model, protocol_params, resolve_data_yaml, run_training, training_wrapper,
                    validate_checkpoint, write_json)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="数据集目录或 data.yaml；缺省用本项目根目录下的 dataset/ 文件夹")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数（默认 100）")
    parser.add_argument("--tag", help="输出目录标签（artifacts/00_f03_<tag>）；A/B 对比时用，避免覆盖正式结果")
    parser.add_argument("--device", default="0", help="CUDA 设备号或 cpu")
    parser.add_argument("--batches", type=int, help="冒烟模式：只跑这么多个 batch 就停")
    return parser.parse_args()


def main():
    args = parse_args()
    params = protocol_params(epochs=args.epochs, patience=0, device=args.device)
    smoke = args.batches is not None
    out_dir = ARTIFACTS / ("00_f03_smoke" if smoke else f"00_f03{'' if not args.tag else '_' + args.tag}")
    data = resolve_data_yaml(args.data, out_dir)

    print(f"===== 第 0 步 · 训练稠密 F03（epochs={args.epochs}"
          f"{'，冒烟模式 ' + str(args.batches) + ' 个 batch' if smoke else ''}）=====")
    print(f"数据: {data}")
    model = build_f03_initialization()

    checkpoint = run_training(training_wrapper(model), out_dir,
                              partial(TrainerWithModel, model_to_train=model), params, data, args.batches)
    dense = load_yolo_model(checkpoint)
    metrics = validate_checkpoint(dense, out_dir, params, data)
    write_json(out_dir / "metrics.json", metrics)

    overall = metrics["overall"]
    print(f"\n验证集 mAP50={overall['map50']:.4f}  mAP50-95={overall['map50_95']:.4f}")
    if smoke:
        print("冒烟测试通过：稠密 F03 训练 → 保存 → 重新加载 → 验证 整条链路都能跑通。")
    elif args.tag:
        print(f"本次是带 --tag 的对比运行（{checkpoint}），不作为正式的稠密 F03。")
    else:
        shutil.copy2(checkpoint, DENSE_F03)
        print(f"稠密 F03 已保存: {DENSE_F03}\n下一步: 01_sparsify.py（稀疏化微调，会自动使用这份权重）")


if __name__ == "__main__":
    main()
