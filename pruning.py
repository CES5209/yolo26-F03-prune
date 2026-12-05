# -*- coding: utf-8 -*-
r"""torch-pruning 1.6.0 适配：让它在 PyTorch 2.x + YOLO26（C3k2）上正确工作。

torch-pruning 靠沿反向图追踪来建“通道依赖图”。PyTorch 2.x 里 tensor.chunk() 的各分块共享
同一个 SplitBackward0 节点，追踪器分不清哪一块是哪一块；它又把切片当成通道数不变的操作。
本模块用三个补丁绕过（仅在建图期间生效，建完立即恢复），并在建图前确保模型浮点参数开启
requires_grad（避免加载 EMA 检查点时反向图为空）。
"""
import torch
import torch_pruning as tp
from torch import nn
from ultralytics.nn.modules.block import C2f, C3k2


def traced_forward(self, x):
    """建图期间替换 C3k2/C2f.forward。数值上与原实现相同，只是把 chunk 换成切片并耦合两半。"""
    t = self.cv1(x)
    c = t.shape[1] // 2
    y0, y1 = t[:, 0:c], t[:, c:2 * c]
    y = [y0 + 0.0 * y1, y1]
    y.extend(m(y[-1]) for m in self.m)
    return self.cv2(torch.cat(y, 1))


def slice_out_channels(self, layer):
    """建图期间替换 tp.ops.SlicePruner.get_out_channels：切片节点的输出通道数。"""
    if layer.start is None or layer.end is None or layer.end > 10 ** 6:
        return None
    return (layer.end - layer.start) // layer.step


class PairedBNScaleImportance(tp.importance.BNScaleImportance):
    """通道重要性 = BN γ 的幅值（network slimming）；cv1 的上下两半取较大者，使配对同进同退。"""

    def __init__(self, paired_convs):
        super().__init__()
        self.paired_convs = list(paired_convs)

    def __call__(self, group):
        imp = super().__call__(group)
        if imp is not None and any(group[0][0].source.module is c for c in self.paired_convs):
            halves = imp.view(2, -1)
            imp = torch.cat([torch.maximum(halves[0], halves[1])] * 2)
        return imp


def detach_fusion_branches(model):
    """临时摘下检测头上的全部融合分支（F03 为 P4 PooledViT + P5 ResidualSS2D），返回 (宿主, 原分支)。

    两条融合分支本身均为保护对象（接口 L19 / L22 输出通道不变），摘下来剪、剪完挂回，结果完全等价。
    """
    consumer = model.model[23]
    branches = getattr(consumer, "input_branches", None)
    if branches is not None:
        consumer.input_branches = nn.ModuleDict()
    return consumer, branches


def reattach_fusion_branches(consumer, branches):
    """把摘下的融合分支原样挂回检测头。"""
    if branches is not None:
        consumer.input_branches = branches


def prune_model(model, ratio, example, ignored_layers):
    """对 model 就地做结构化剪枝，返回 {卷积模块: 原始输出通道中被剪掉的下标列表}。"""
    # ultralytics 保存的训练检查点默认加载 EMA 权重，里面所有参数的 requires_grad 都是 False；
    # torch-pruning 靠反向图（grad_fn）追踪通道依赖，全 False 时建不出依赖图、会导致什么都不剪。
    for param in model.parameters():
        if param.is_floating_point():
            param.requires_grad_(True)

    paired = [block.cv1.conv for block in model.modules() if isinstance(block, (C2f, C3k2))]
    saved = (C2f.forward, C3k2.forward, tp.ops.SlicePruner.get_out_channels)
    C2f.forward = C3k2.forward = traced_forward
    tp.ops.SlicePruner.get_out_channels = slice_out_channels
    try:
        pruner = tp.pruner.MagnitudePruner(
            model,
            example_inputs=example,
            importance=PairedBNScaleImportance(paired),
            pruning_ratio=ratio,
            global_pruning=False,
            ignored_layers=ignored_layers,
            round_to=4,
        )
    finally:
        C2f.forward, C3k2.forward, tp.ops.SlicePruner.get_out_channels = saved

    remaining = {conv: list(range(conv.out_channels))
                 for conv in model.modules() if isinstance(conv, nn.Conv2d)}
    removed = {}
    for group in pruner.step(interactive=True):
        for dep, idxs in group:
            conv = dep.target.module
            if isinstance(conv, nn.Conv2d) and dep.handler.__name__ == "prune_out_channels" and len(idxs) > 0:
                gone = set(idxs)
                removed.setdefault(conv, []).extend(remaining[conv][i] for i in gone)
                remaining[conv] = [c for i, c in enumerate(remaining[conv]) if i not in gone]
        group.prune()
    if ratio > 0 and not removed:
        raise RuntimeError("没有剪掉任何通道：依赖图可能未正确追踪（检查模型是否已被融合或参数 requires_grad 为 False）。")
    # 同步 C2f/C3k2 的 .c 属性：推理时 forward() 用 chunk(2,1) 不看 .c，但导出时 ultralytics 会切到
    # forward_split() 用 split((self.c, self.c), 1)，若不更新会导致 ONNX 导出报 split_with_sizes 错。
    for block in model.modules():
        if isinstance(block, (C2f, C3k2)):
            block.c = block.cv1.conv.out_channels // 2
    return {conv: sorted(idxs) for conv, idxs in removed.items()}
