# -*- coding: utf-8 -*-
r"""第 2 步 · 结构化剪枝（F03）：按 BN γ 排名删除整条通道，参数量与 GFLOPs 真实下降。

剪枝范围：原生 0–21 层；L10（C2PSA）、L19（ViT 分支接口）、L22（Mamba 分支接口）、
L23（检测头 + ViT + Mamba 两条融合分支）的输出通道不剪，见 common.PROTECTED_LAYERS。
剪完自动做双精度掩码等价性检验（verify.py），不通过就不保存。

输入：--input 缺省用第 1 步产物 artifacts/01_sparsify/weights/best.pt；
      不存在时回退稠密 F03（= 跳过稀疏化直接剪）；coco 仅做流程自检。
输出：artifacts/02_pruned/pruned.pt（模型对象）+ prune_report.md。

运行（激活虚拟环境后，在项目根目录执行）：
  python 02_prune.py --ratio 0.25
"""
import argparse
import copy
import time

import torch

import pruning
import verify
from common import (ARTIFACTS, IMGSZ, PROTECTED_LAYERS, count_params, fused_copy, profiler_gflops,
                    protected_leaf_layers, resolve_f03_input, write_json)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", help="稀疏化后的 best.pt；缺省第 1 步产物→回退稠密 F03；coco 仅自检")
    parser.add_argument("--ratio", type=float, default=0.25, help="每个可剪卷积删除的通道比例（默认 0.25）")
    parser.add_argument("--device", default="0", help="CUDA 设备号或 cpu（只用于统计 GFLOPs）")
    return parser.parse_args()


def resolve_input(path):
    sparse = ARTIFACTS / "01_sparsify" / "weights" / "best.pt"
    if not path:
        if sparse.is_file():
            return str(sparse), "第 1 步稀疏化产物"
        return None, "没有第 1 步产物，回退到稠密 F03（即跳过稀疏化直接剪）"
    return path, "命令行指定"


def layer_channels(model):
    from torch import nn
    return {index: [m.out_channels for m in layer.modules() if isinstance(m, nn.Conv2d)]
            for index, layer in enumerate(model.model)}


def measure(model, device):
    fused = fused_copy(model).to(device)
    return {"params": count_params(fused), "gflops": profiler_gflops(fused)}


def main():
    args = parse_args()
    use_cuda = args.device != "cpu" and torch.cuda.is_available()
    device = torch.device(f"cuda:{args.device}" if use_cuda else "cpu")
    path, note = resolve_input(args.input)
    model, source = resolve_f03_input(path)
    model = model.to("cpu").eval()
    example = torch.zeros(1, 3, IMGSZ, IMGSZ)
    with torch.no_grad():
        model(example)

    print(f"===== 第 2 步 · F03 结构化剪枝（比例 {args.ratio:.0%}）=====")
    print(f"输入: {source}（{note}）")
    before = measure(model, device)
    channels_before = layer_channels(model)
    reference = copy.deepcopy(model)
    print(f"剪枝前: params={before['params']:,}  GFLOPs={before['gflops']:.2f}")

    consumer, branches = pruning.detach_fusion_branches(model)
    removed = pruning.prune_model(model, args.ratio, example, protected_leaf_layers(model))
    pruning.reattach_fusion_branches(consumer, branches)

    passed, diffs, head_diff = verify.verify_mask_equivalence(reference, model, removed)
    worst = max(d for d in diffs.values() if isinstance(d, float))
    if passed:
        print(f"掩码等价性检验通过：{len(diffs)} 层逐层一致（最大绝对差 {worst:.2e}），"
              f"检测头输出最大差 {head_diff:.2e}")
    else:
        print("掩码等价性检验未通过！以下层不一致（不要使用这次的剪枝结果）：")
        for index, diff in diffs.items():
            if not isinstance(diff, float) or diff > 1e-6:
                print(f"  L{index}: {diff if isinstance(diff, str) else f'{diff:.3e}'}")
        raise SystemExit(2)

    model = model.float().eval()
    after = measure(model, device)
    channels_after = layer_channels(model)
    changes = [(index, channels_before[index], channels_after[index])
               for index in sorted(channels_before) if channels_before[index] != channels_after[index]]
    params_drop = 1 - after["params"] / before["params"]
    gflops_drop = 1 - after["gflops"] / before["gflops"]

    out_dir = ARTIFACTS / "02_pruned"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model, out_dir / "pruned.pt")
    names = {module: name for name, module in model.named_modules()}
    write_json(out_dir / "prune_stats.json", {
        "input": source, "input_note": note, "ratio": args.ratio,
        "protected_layers": list(PROTECTED_LAYERS), "before": before, "after": after,
        "mask_equivalence": {"passed": passed, "worst_layer_diff": worst, "head_output_diff": head_diff},
        "pruned_channels": {names[conv]: idxs for conv, idxs in removed.items()},
    })

    report = [
        f"# F03 第 2 步剪枝报告（比例 {args.ratio:.0%}）",
        "",
        f"- 日期: {time.strftime('%Y-%m-%d %H:%M')}",
        f"- 输入: {source}（{note}）",
        "- 保护层（输出通道不剪）: L10 C2PSA / L19 ViT 接口 / L22 Mamba 接口 / L23 检测头+ViT+Mamba 分支",
        "",
        f"- params: {before['params']:,} → {after['params']:,}（-{params_drop:.1%}）",
        f"- GFLOPs: {before['gflops']:.2f} → {after['gflops']:.2f}（-{gflops_drop:.1%}）",
        f"- 掩码等价性检验: 通过（{len(diffs)} 层逐层一致，最大绝对差 {worst:.2e}）",
        "- params 与 GFLOPs 均为**融合后**的值（Conv+BN 融合、跳过训练专用的 one2many 分支），即真实推理计算量",
        "",
        "## 发生通道变化的层（按卷积出现顺序，旧 → 新）",
        "",
    ]
    report += [f"- L{index}: {old} → {new}" for index, old, new in changes]
    report += ["", f"模型已保存: {out_dir / 'pruned.pt'}（第 3 步微调的输入）"]
    (out_dir / "prune_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print(f"剪枝后: params={after['params']:,}（-{params_drop:.1%}）  "
          f"GFLOPs={after['gflops']:.2f}（-{gflops_drop:.1%}）")
    print(f"通道发生变化的层: {', '.join(f'L{i}' for i, _, _ in changes) or '无'}")
    print(f"模型已保存: {out_dir / 'pruned.pt'}")
    print(f"报告已写入: {out_dir / 'prune_report.md'}")
    print("下一步: 03_finetune.py（微调恢复精度）")


if __name__ == "__main__":
    main()
