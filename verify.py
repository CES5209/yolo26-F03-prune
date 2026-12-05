# -*- coding: utf-8 -*-
r"""剪枝一致性自检：掩码等价性（mask equivalence）。

通道剪枝接对了的充要条件：把“原模型”中被剪通道的输出全部置零，它在前向中的表现应当与
“剪枝后模型”逐元素相同（在保留下来的通道上）。在 CPU 双精度下逐层比较。
"""
import copy

import torch
from torch import nn
from ultralytics.nn.modules.conv import Concat, Conv as UConv


def output_conv(layer):
    if isinstance(layer, UConv):
        return layer.conv
    if isinstance(getattr(layer, "cv2", None), UConv):
        return layer.cv2.conv
    return None


def kept_channels(pruned, removed):
    kept, width = {}, {}
    for index, layer in enumerate(pruned.model):
        if isinstance(layer, Concat):
            channels, offset = [], 0
            for source in layer.f:
                source = index + source if source < 0 else source
                channels += [offset + c for c in kept[source]]
                offset += width[source]
            kept[index], width[index] = channels, offset
        elif isinstance(layer, nn.Upsample):
            kept[index], width[index] = kept[index - 1], width[index - 1]
        else:
            conv = output_conv(layer)
            if conv is None:
                continue
            gone = set(removed.get(conv, ()))
            kept[index] = [c for c in range(conv.out_channels + len(gone)) if c not in gone]
            width[index] = conv.out_channels + len(gone)
    return kept


def _install_masks(reference, names, removed):
    modules = dict(reference.named_modules())
    hooks = []
    for conv, idxs in removed.items():
        block = modules[names[conv].rsplit(".", 1)[0]]
        keep = torch.ones(block.conv.out_channels, dtype=block.conv.weight.dtype)
        keep[idxs] = 0
        hooks.append(block.register_forward_hook(
            lambda module, inputs, output, keep=keep: output * keep.view(1, -1, 1, 1)))
    return hooks


def _capture(model, store):
    return [layer.register_forward_hook(
        lambda module, inputs, output, index=layer.i: store.__setitem__(index, output))
        for layer in model.model if hasattr(layer, "i")]


def _as_double(model):
    model.double()
    for value in ("anchors", "strides"):
        tensor = getattr(model.model[-1], value, None)
        if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
            setattr(model.model[-1], value, tensor.double())
    return model


def verify_mask_equivalence(reference, pruned, removed, imgsz=640):
    names = {module: name for name, module in pruned.named_modules()}
    kept = kept_channels(pruned, removed)
    torch.manual_seed(0)
    example = torch.randn(1, 3, imgsz, imgsz, dtype=torch.float64)

    reference = _as_double(copy.deepcopy(reference)).eval()
    pruned = _as_double(copy.deepcopy(pruned)).eval()
    hooks = _install_masks(reference, names, removed)
    expected, actual = {}, {}
    hooks += _capture(reference, expected)
    hooks += _capture(pruned, actual)
    with torch.no_grad():
        reference(example)
        pruned(example)
    for hook in hooks:
        hook.remove()

    passed, diffs = True, {}
    for index in sorted(kept):
        want, got = expected[index][:, kept[index]], actual[index]
        if want.shape != got.shape:
            passed = False
            diffs[index] = f"形状不一致 {tuple(want.shape)} vs {tuple(got.shape)}"
            continue
        diffs[index] = float((want - got).abs().max())
        passed &= bool(torch.allclose(want, got, rtol=1e-6, atol=1e-8))
    want_head, got_head = expected[23][0], actual[23][0]
    same_shape = want_head.shape == got_head.shape
    head = float((want_head - got_head).abs().max()) if same_shape else float("nan")
    return passed, diffs, head
