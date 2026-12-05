# -*- coding: utf-8 -*-
r"""第 1 步 · 稀疏化微调：从训练好的 F03 出发，用解耦近端 L1 把冗余通道的 BN γ 往零压。

这一步可以跳过（直接跑 02_prune.py 会直接按稠密 F03 的 γ 排名剪枝）。

输入：--input 缺省自动查找 artifacts/f03_dense.pt；特殊值 coco 仅做流程自检。
输出：artifacts/01_sparsify/（weights/best.pt、sparsity.json、metrics.json）。
      冒烟模式（--batches N）只跑 N 个 batch 就停，输出到 artifacts/01_sparsify_smoke/。

运行（激活虚拟环境后，在项目根目录执行）：
  python 01_sparsify.py --device 0
  流程自检：加 --input coco --batches 3
"""
import argparse
from functools import partial

from common import (ARTIFACTS, SparseTrainer, bn_modules, load_yolo_model,
                    protocol_params, resolve_data_yaml, resolve_f03_input, run_training,
                    sparsity_report, training_wrapper, validate_checkpoint, write_json)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", help="F03 best.pt 路径；缺省自动查找稠密 F03；coco=从 COCO 初始化（仅自检）")
    parser.add_argument("--data", help="数据集目录或 data.yaml；缺省用本项目根目录下的 dataset/ 文件夹")
    parser.add_argument("--epochs", type=int, default=50, help="稀疏化微调轮数（默认 50）")
    parser.add_argument("--l1-lambda", type=float, default=0.12,
                        help="解耦近端 L1 收缩强度（相对 lr_bn 的比例），建议 0.08~0.20（默认 0.12）")
    parser.add_argument("--bn-lr-scale", type=float, default=8.0,
                        help="候选剪枝层 BN γ 独立学习率倍率（默认 8.0，仅影响可剪层 BN γ）")
    parser.add_argument("--device", default="0", help="CUDA 设备号或 cpu")
    parser.add_argument("--batches", type=int, help="冒烟模式：只跑这么多个 batch 就停")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.l1_lambda >= 1.0:
        print(f"警告：--l1-lambda={args.l1_lambda:g} >= 1.0，L1 收缩步幅不小于 AdamW 最大任务回拉步幅，"
              f"可能导致全部通道 γ 塌缩到 0（建议 0.08~0.20，默认 0.12）。")
    model, source = resolve_f03_input(args.input)
    before = sparsity_report(model)

    params = protocol_params(epochs=args.epochs, device=args.device)
    gammas = [m.weight for m in bn_modules(model)]
    wrapper = training_wrapper(model)
    smoke = args.batches is not None
    out_dir = ARTIFACTS / ("01_sparsify_smoke" if smoke else "01_sparsify")
    data = resolve_data_yaml(args.data, out_dir)

    print(f"===== 第 1 步 · F03 稀疏化微调（epochs={args.epochs}, λ={args.l1_lambda:g}, "
          f"bn_lr×{args.bn_lr_scale:g}"
          f"{'，冒烟模式 ' + str(args.batches) + ' 个 batch' if smoke else ''}）=====")
    print(f"输入: {source}")
    print(f"数据: {data}")
    print(f"剪枝候选 BN 通道数: {before['channels']:,}（原生 0–21 层，L10/L19 保护层除外）")
    print(f"稀疏化前: |γ|<0.01 占比 {before['near_zero_share']:.1%}，"
          f"p25={before['gamma_p25']:.3f} / p50={before['gamma_p50']:.3f} / p75={before['gamma_p75']:.3f}")

    checkpoint = run_training(wrapper, out_dir,
                              partial(SparseTrainer, model_to_train=model,
                                      l1_lambda=args.l1_lambda, bn_lr_scale=args.bn_lr_scale, gammas=gammas),
                              params, data, batches=args.batches)
    trained = load_yolo_model(checkpoint)
    after = sparsity_report(trained)
    metrics = validate_checkpoint(trained, out_dir, params, data)
    write_json(out_dir / "sparsity.json", {"input": source, "l1_lambda": args.l1_lambda,
                                           "bn_lr_scale": args.bn_lr_scale,
                                           "epochs": args.epochs, "smoke": smoke,
                                           "before": before, "after": after})
    write_json(out_dir / "metrics.json", metrics)

    overall = metrics["overall"]
    print(f"\n|γ|<0.01 的通道占比: {before['near_zero_share']:.1%} → {after['near_zero_share']:.1%}；"
          f"|γ| 均值: {before['gamma_mean']:.4f} → {after['gamma_mean']:.4f}")
    print(f"|γ| 分位数 (p25 / p50 / p75): "
          f"{before['gamma_p25']:.3f}/{before['gamma_p50']:.3f}/{before['gamma_p75']:.3f} → "
          f"{after['gamma_p25']:.3f}/{after['gamma_p50']:.3f}/{after['gamma_p75']:.3f}")
    print(f"验证集 mAP50={overall['map50']:.4f}  mAP50-95={overall['map50_95']:.4f}")
    if smoke:
        print("冒烟测试通过：F03 稀疏化训练 → 保存 → 重新加载 → 统计 → 验证 整条链路都能跑通。")
    else:
        print(f"权重已保存: {checkpoint}\n下一步: 02_prune.py（默认会自动使用这份权重）")


if __name__ == "__main__":
    main()
