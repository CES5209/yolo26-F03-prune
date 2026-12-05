# -*- coding: utf-8 -*-
r"""第 4 步 · 汇总对比（F03）：稠密 F03 / 稀疏化后 / 剪枝未微调 / 剪枝+微调。

每个存在的检查点统计：params、GFLOPs（融合后 profiler 直测）、本机设备延迟与验证集 mAP。
结果打印并写入 artifacts/04_report.md。

运行（激活虚拟环境后，在项目根目录执行）：
  python 04_evaluate.py --device 0
"""
import argparse
import time

import torch

from common import (ARTIFACTS, count_params, find_f03_checkpoint, fused_copy, latency_ms,
                    load_yolo_model, profiler_gflops, protocol_params, resolve_data_yaml,
                    validate_checkpoint)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="数据集目录或 data.yaml；缺省用本项目根目录下的 dataset/ 文件夹")
    parser.add_argument("--device", default="0", help="CUDA 设备号或 cpu")
    return parser.parse_args()


def collect_entries():
    return [
        ("稠密F03", find_f03_checkpoint(), "yolo"),
        ("稀疏化后（01）", ARTIFACTS / "01_sparsify" / "weights" / "best.pt", "yolo"),
        ("剪枝未微调（02）", ARTIFACTS / "02_pruned" / "pruned.pt", "torch"),
        ("剪枝+微调（03）", ARTIFACTS / "03_finetune" / "weights" / "best.pt", "yolo"),
    ]


def main():
    args = parse_args()
    use_cuda = args.device != "cpu" and torch.cuda.is_available()
    device = torch.device(f"cuda:{args.device}" if use_cuda else "cpu")
    params = protocol_params(device=args.device)
    data = resolve_data_yaml(args.data, ARTIFACTS)

    print("===== 第 4 步 · F03 剪枝流水线汇总（验证集 mAP，输入 640×640）=====")
    print(f"数据: {data}")
    rows = []
    for name, path, kind in collect_entries():
        if path is None or not path.is_file():
            print(f"  {name:12s} | 跳过（{'稠密 F03 尚未训练' if path is None else path.name + ' 不存在'}）")
            continue
        model = (torch.load(path, map_location="cpu", weights_only=False) if kind == "torch"
                 else load_yolo_model(path))
        fused = fused_copy(model).to(device)
        row = {"name": name, "params": count_params(fused), "gflops": profiler_gflops(fused),
               "ms": latency_ms(fused)}
        metrics = validate_checkpoint(model, ARTIFACTS, params, data)
        row["map50"] = metrics["overall"]["map50"]
        row["map50_95"] = metrics["overall"]["map50_95"]
        rows.append(row)
        print(f"  {name:12s} | params={row['params']:>9,} | {row['gflops']:5.2f} GFLOPs "
              f"| {row['ms']:5.2f} ms | mAP50={row['map50']:.4f} mAP50-95={row['map50_95']:.4f}")
        del model, fused
        if device.type == "cuda":
            torch.cuda.empty_cache()

    lines = [
        "# F03 剪枝流水线汇总",
        "",
        f"- 日期: {time.strftime('%Y-%m-%d %H:%M')}",
        f"- 数据: {data}",
        "- params、GFLOPs 与延迟均在融合后的模型上测（Conv+BN 融合、跳过训练专用的 one2many 分支），"
        "即真实推理计算量；延迟为本机设备（median of 30），仅供相对比较；",
        "- 边缘端（OpenVINO CPU / RK3568）延迟需上目标设备实测。",
        "",
        "| 阶段 | params | GFLOPs | 单图延迟 ms | mAP50 | mAP50–95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['name']} | {row['params']:,} | {row['gflops']:.2f} "
                     f"| {row['ms']:.2f} | {row['map50']:.4f} | {row['map50_95']:.4f} |")
    (ARTIFACTS / "04_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n报告已写入: {ARTIFACTS / '04_report.md'}")


if __name__ == "__main__":
    main()
