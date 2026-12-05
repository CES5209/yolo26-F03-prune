# -*- coding: utf-8 -*-
r"""第 5 步 · 导出部署格式：把训练好的 F03 导出为 ONNX 与 OpenVINO IR，并自动校验数值一致性。

为什么要提前导出：F03 含自定义模块（Phase4Detector / PooledViT / ResidualSS2D），best.pt 依赖本项目代码；
导出成 ONNX / OpenVINO 后只剩标准算子与权重，脱离 PyTorch 和本项目代码，任何设备都能直接推理。

默认导出两份权重到 artifacts/export/：
  dense  —— 稀疏化后（artifacts/01_sparsify/weights/best.pt，不存在时回退 artifacts/f03_dense.pt）
  pruned —— 剪枝+微调后（artifacts/03_finetune/weights/best.pt）

运行（项目根目录）：
  python 05_export.py                     # 导出 dense + pruned 两份的 ONNX 与 OpenVINO
  python 05_export.py --models pruned     # 只导出剪枝版
  python 05_export.py --imgsz 640         # 指定输入尺寸（默认 640，须为 32 的倍数）

部署端输入输出（YOLO26 端到端，已解码、无需 NMS；类别 0=UGV, 1=USV）：
  输入: float32 (1, 3, 640, 640)，RGB，0~1 归一化
  输出: float32 (1, 300, 6) = [x1, y1, x2, y2, conf, cls]
"""
import argparse
import json
import shutil
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from common import ARTIFACTS, DENSE_F03, IMGSZ, VARIANT, count_params, fused_copy, profiler_gflops


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["dense", "pruned"], choices=["dense", "pruned"],
                        help="要导出哪些权重（默认 dense 与 pruned 两者都导）")
    parser.add_argument("--input", help="手动指定单个 .pt 路径（指定后忽略 --models）")
    parser.add_argument("--name", help="配合 --input 使用的输出文件名前缀（默认取输入文件名）")
    parser.add_argument("--imgsz", type=int, default=IMGSZ, help="输入边长（默认 640，须为 32 的倍数）")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset 版本（默认 17）")
    parser.add_argument("--half", action="store_true", help="OpenVINO 权重量化为 FP16（模型体积减半）")
    parser.add_argument("--int8", action="store_true",
                        help="额外导出 OpenVINO INT8 量化版（NNCF，适合树莓派 4B / 边缘 CPU）")
    parser.add_argument("--int8-scope", nargs="+", default=["weights", "conv"],
                        choices=["weights", "conv", "safe", "mixed"],
                        help="INT8 量化范围，可多选（默认 weights conv 两种都导）：weights=仅权重压 INT8"
                             "（树莓派 4B 首选）；conv=卷积 INT8、排除 ARM64 易出错的算子；"
                             "safe=最保守；mixed=全图混合精度（仅 x86）")
    parser.add_argument("--calib-data", help="INT8 校准与验证用数据集目录或 data.yaml（缺省用 dataset/）")
    parser.add_argument("--calib-samples", type=int, default=300, help="INT8 校准图数量（默认 300）")
    parser.add_argument("--no-simplify", action="store_true", help="跳过 onnxslim 图简化")
    parser.add_argument("--no-verify", action="store_true", help="跳过导出后的数值校验与 CPU 测速")
    return parser.parse_args()


def resolve_targets(args):
    if args.input:
        path = Path(args.input)
        stem = args.name or path.stem
        return [(stem, path, "命令行指定")]
    sparse = ARTIFACTS / "01_sparsify" / "weights" / "best.pt"
    dense_path = sparse if sparse.is_file() else DENSE_F03
    dense_note = "稀疏化后（01）" if sparse.is_file() else "稠密 F03（00）"
    mapping = {
        "dense": (f"{VARIANT.lower()}_dense", dense_path, dense_note),
        "pruned": (f"{VARIANT.lower()}_pruned", ARTIFACTS / "03_finetune" / "weights" / "best.pt",
                   "剪枝 25% + 微调后（03，轻量化）"),
    }
    return [mapping[tag] for tag in args.models]


def torch_reference(wrapper, image):
    """PyTorch 融合模型在 CPU 上的推理输出（float32 numpy），作为三端对齐基准。"""
    fused = fused_copy(wrapper.model).to("cpu").float().eval()
    with torch.no_grad():
        out = fused(torch.from_numpy(image))
    return (out[0] if isinstance(out, tuple) else out).numpy()


def sync_pruned_attrs(model):
    """同步剪枝后 C2f/C3k2 的 .c 属性：ultralytics 导出时会切到 forward_split() 用 split((self.c, self.c), 1)。"""
    from ultralytics.nn.modules.block import C2f, C3k2
    for block in model.modules():
        if isinstance(block, (C2f, C3k2)):
            block.c = block.cv1.conv.out_channels // 2


def export_onnx(wrapper, dst_onnx, imgsz, opset, simplify):
    """用 ultralytics 导出带完整 metadata 的静态 ONNX，并移动到 dst_onnx。"""
    sync_pruned_attrs(wrapper.model)
    # ViT 的 MultiheadAttention 在 eval 下会走融合算子 _native_multi_head_attention，ONNX opset 17 不支持；
    # 导出期间临时关闭 mha fastpath，退回标准 MatMul+Softmax（数学完全等价），导完立刻恢复。
    prev_mha = torch.backends.mha.get_fastpath_enabled() if hasattr(torch.backends, "mha") else None
    if prev_mha is not None:
        torch.backends.mha.set_fastpath_enabled(False)
    try:
        raw = Path(wrapper.export(format="onnx", imgsz=imgsz, opset=opset, simplify=simplify,
                                  dynamic=False, batch=1, device="cpu", verbose=False))
    finally:
        if prev_mha is not None:
            torch.backends.mha.set_fastpath_enabled(prev_mha)
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    if raw.resolve() != dst_onnx.resolve():
        shutil.move(str(raw), str(dst_onnx))
    return dst_onnx


def _letterbox_rgb(bgr, imgsz):
    """与 ultralytics 推理一致的 letterbox 预处理 → float32 (1, 3, imgsz, imgsz) RGB [0, 1]。"""
    import cv2
    h, w = bgr.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_h, pad_w = (imgsz - nh) / 2.0, (imgsz - nw) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def find_split_images(calib_data, max_samples=None, split="train"):
    """收集数据集某个划分的图片路径：INT8 校准用训练集（不泄漏验证集），逐框对比用验证集。"""
    names = [split] + {"valid": ["val"], "val": ["valid"]}.get(split, [])
    candidates = []
    if calib_data:
        src = Path(calib_data)
        if src.is_file() and src.suffix.lower() in (".yaml", ".yml"):
            spec = yaml.safe_load(src.read_text(encoding="utf-8-sig")) or {}
            root = Path(spec.get("path") or src.parent)
            if not root.is_absolute():
                root = (src.parent / root).resolve()
            candidates.append(root / str(spec.get(split, f"{split}/images")))
        else:
            candidates += [src / name / "images" for name in names] + [src / name for name in names]
    else:
        for base in (ARTIFACTS.parent / "dataset",
                     ARTIFACTS.parent.parent / "yolo26-F01-prune" / "dataset"):
            candidates += [base / name / "images" for name in names] + [base / name for name in names]
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    for folder in candidates:
        if folder.is_dir():
            imgs = sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)
            if imgs:
                if max_samples and len(imgs) > max_samples:
                    step = len(imgs) / max_samples
                    imgs = [imgs[int(i * step)] for i in range(max_samples)]
                return imgs
    raise SystemExit(f"找不到{split}图片，请用 --calib-data 指定数据集目录。")


def find_calib_images(calib_data, max_samples):
    """INT8 校准图片（取训练集）。"""
    return find_split_images(calib_data, max_samples, split="train")


def _save_ov_bundle(ov_model, dst_dir, stem, wrapper, imgsz, compress_to_fp16=False):
    import openvino as ov
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    xml_path = dst_dir / f"{stem}.xml"

    names = wrapper.model.names
    if isinstance(names, list):
        names = dict(enumerate(names))
    ov_model.set_rt_info("YOLO", ["model_info", "model_type"])
    ov_model.set_rt_info(True, ["model_info", "reverse_input_channels"])
    ov_model.set_rt_info(114, ["model_info", "pad_value"])
    ov_model.set_rt_info([255.0], ["model_info", "scale_values"])
    ov_model.set_rt_info(0.7, ["model_info", "iou_threshold"])
    ov_model.set_rt_info([str(v).replace(" ", "_") for v in names.values()], ["model_info", "labels"])
    ov_model.set_rt_info("fit_to_window_letterbox", ["model_info", "resize_type"])
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=compress_to_fp16)

    metadata = {
        "description": f"{VARIANT} ({stem}) exported to OpenVINO",
        "stride": int(max(wrapper.model.stride)),
        "task": getattr(wrapper.model, "task", "detect"),
        "batch": 1,
        "imgsz": [imgsz, imgsz],
        "names": {int(k): str(v) for k, v in names.items()},
        "channels": int(wrapper.model.yaml.get("channels", 3)),
        "end2end": bool(getattr(wrapper.model, "end2end", True)),
    }
    (dst_dir / "metadata.yaml").write_text(
        yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return dst_dir, xml_path


def export_openvino_from_onnx(onnx_path, dst_dir, stem, wrapper, imgsz, half=False):
    """从已导出的 ONNX 转换 OpenVINO IR（.xml + .bin）并写入 ultralytics 兼容的 metadata.yaml。"""
    import openvino as ov
    ov_model = ov.convert_model(str(onnx_path))
    return _save_ov_bundle(ov_model, dst_dir, stem, wrapper, imgsz, compress_to_fp16=half)


# 背景：树莓派 4B（Cortex-A72，ARMv8.0，无 sdot/udot 指令）上 OpenVINO 的 ARM64 CPU 插件对 MatMul、
# Interpolate、Gather 等算子的 INT8 路径支持不全，全图混合量化在 compile_model 阶段会报
# “object is not initialized”，所以量化范围要分档（见 export_openvino_int8 与 INT8_SCOPE_NOTE）。
# safe 作用域的“可量化算子”白名单（最保守）：只量化普通卷积及其周围的加/乘/拼接。
CONV_SCOPE_ALLOWED = {"Convolution", "GroupConvolution", "Add", "Multiply", "Concat", "Convert",
                      "Transpose", "Reshape", "Unsqueeze", "Squeeze", "Slice", "Swish",
                      "Constant", "Parameter", "Result", "FakeQuantize", "Output"}
# ARM64 CPU 插件上 INT8 路径支持不全、需要保持高精度的算子类型（Cortex-A72 没有 sdot/udot 指令）
RISKY_TYPES = ["MatMul", "Interpolate", "Gather", "GatherElements", "ReduceSum", "TopK", "Tile", "Softmax",
               "Einsum", "Exp", "SoftPlus", "MVN", "Sigmoid", "FloorMod", "ReduceMax", "Subtract", "Divide"]
INT8_SUFFIX = {"weights": "_w8", "conv": "_int8", "safe": "_int8_safe", "mixed": "_int8_mixed"}
INT8_SCOPE_NOTE = {
    "weights": "仅权重压 INT8、激活保持 FP32，不插 FakeQuantize，精度几乎无损",
    "conv": "卷积 INT8 量化，MatMul/Interpolate/Gather/深度卷积等保持高精度",
    "safe": "只量化普通卷积及其周边加/乘/拼接，最保守",
    "mixed": "全图混合精度，仅 x86 可用（树莓派 4B 的 ARM64 插件编译会失败）",
}


def _depthwise_conv_names(ov_model):
    """深度卷积（groups = 通道数）的节点名：计算量很小，ARM64 上 INT8 支持参差不齐，一律不量化。"""
    names = []
    for op in ov_model.get_ops():
        if op.get_type_name() != "GroupConvolution":
            continue
        try:
            shape = op.input_value(1).get_node().get_output_tensor(0).get_shape()   # [G, C_out/G, C_in/G, kH, kW]
        except Exception:
            continue
        if len(shape) == 5 and shape[1] == 1 and shape[2] == 1:
            names.append(op.get_friendly_name())
    return names


def export_openvino_int8(onnx_path, dst_dir, stem, wrapper, imgsz, calib_imgs, scope="weights"):
    """INT8 量化（NNCF）。scope 四选一：
      weights —— 仅把权重压成 INT8（nncf.compress_weights）：不插 FakeQuantize，激活仍是 FP32，
                 图结构与浮点版相同，精度几乎无损（树莓派 4B 等 ARMv8.0 设备首选）；
      conv    —— 卷积做 INT8 量化，但 MatMul/Interpolate/Gather/ReduceSum/深度卷积等保持高精度
                 （ARM64 CPU 插件对这些算子的 INT8 路径支持不全）；
      safe    —— 只量化普通卷积及其周围的加/乘/拼接，最保守（ARM64 仍编译失败时的最后手段）；
      mixed   —— 全图混合精度，仅 x86 可用（树莓派 4B 的 ARM64 CPU 插件 compile_model 会失败）。
    """
    import re
    import cv2
    import nncf
    import openvino as ov

    ov_model = ov.convert_model(str(onnx_path))
    if scope == "weights":
        # 绕过 OpenVINO CPU 插件的一个图优化 bug：切片（chunk）后紧接的 1x1 卷积若压缩权重，
        # 编译时会在 ConvertWeightCompressedConv1x1ToMatmul 阶段失败，这类卷积保持 FP32。
        bypass = []
        for op in ov_model.get_ops():
            if op.get_type_name() in ("Convolution", "GroupConvolution"):
                kernel = op.input_value(1).get_node().get_output_tensor(0).get_shape()[-2:]
                if op.input_value(0).get_node().get_type_name() == "VariadicSplit" and kernel == [1, 1]:
                    bypass.append(re.escape(op.get_friendly_name()))
        compressed = nncf.compress_weights(
            ov_model, ignored_scope=nncf.IgnoredScope(patterns=bypass, validate=False))
        return _save_ov_bundle(compressed, dst_dir, stem, wrapper, imgsz, compress_to_fp16=False)

    def transform(img_path):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            return np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
        return _letterbox_rgb(bgr, imgsz)

    calib_dataset = nncf.Dataset(calib_imgs, transform)
    head_patterns = [r".*model\.23/.*(Add|Sub|Mul|Div).*"]       # 检测头里的框解码四则运算保持高精度
    dw_patterns = [re.escape(name) for name in _depthwise_conv_names(ov_model)]
    if scope == "conv":
        # ARM64 上容易出问题的算子全部保持高精度；深度卷积按节点名逐个排除
        ignored_types, patterns = RISKY_TYPES, head_patterns + dw_patterns
    elif scope == "safe":
        # 白名单之外的所有算子类型都不量化（最保守）
        ignored_types = sorted({op.get_type_name() for op in ov_model.get_ops()} - CONV_SCOPE_ALLOWED)
        patterns = head_patterns + dw_patterns
    else:
        ignored_types, patterns = ["Sigmoid", "Softmax", "Exp", "SoftPlus", "MVN"], head_patterns
    quantized = nncf.quantize(
        model=ov_model,
        calibration_dataset=calib_dataset,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(calib_imgs),
        ignored_scope=nncf.IgnoredScope(patterns=patterns, types=ignored_types, validate=False),
    )
    return _save_ov_bundle(quantized, dst_dir, stem, wrapper, imgsz, compress_to_fp16=False)


def count_fakequantize(xml_path):
    """统计 IR 里的 FakeQuantize 节点数，用来确认量化范围收窄是否生效。"""
    import openvino as ov
    return sum(op.get_type_name() == "FakeQuantize" for op in ov.Core().read_model(str(xml_path)).get_ops())


def eval_openvino_map(ov_dir, data_yaml, imgsz):
    """用 ultralytics 在验证集上实测 OpenVINO 模型的 mAP50 / mAP50-95。

    编译时固定 f32 计算精度：支持 AVX-512 BF16 的 CPU 上 OpenVINO 默认用 bf16 计算，会给所有模型
    （包括浮点版）额外引入数值扰动，掩盖量化本身的影响；树莓派等部署端本来也是 f32 计算。
    """
    import openvino as ov
    original = ov.Core.compile_model

    def compile_pinned(self, model, device_name=None, config=None, *args, **kwargs):
        config = dict(config or {})
        config.setdefault("INFERENCE_PRECISION_HINT", "f32")
        return original(self, model, device_name, config, *args, **kwargs)

    ov.Core.compile_model = compile_pinned
    try:
        res = YOLO(str(ov_dir), task="detect", verbose=False).val(
            data=str(data_yaml), imgsz=imgsz, batch=1, device="cpu",
            conf=0.001, iou=0.7, max_det=300, plots=False, verbose=False,
            project=str(ARTIFACTS / "export"), name="val_tmp", exist_ok=True,
        )
    finally:
        ov.Core.compile_model = original
    return float(res.box.map50), float(res.box.map)


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def detection_agreement(ref_xml, xml, images, imgsz, conf=0.25):
    """逐框对比：验证集每张图上，量化版与浮点版在 conf≥阈值下的检测框能否配上（同类且 IoU≥0.5）。

    验证集不大时 mAP 的噪声约有 ±1%，而这个指标是确定性的，能直接看出量化有没有弄丢“有把握的检测”
    （lost_confident = 浮点版 conf≥0.5、量化版却跌破阈值的框数）。
    """
    import cv2
    import openvino as ov

    def run_all(path):
        model = ov.Core().compile_model(path, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
        return [model([_letterbox_rgb(cv2.imread(str(p)), imgsz)])[model.outputs[0]][0] for p in images]

    def best_conf(rows, box):
        return max((float(r[4]) for r in rows if r[5] == box[5] and _iou(box, r) >= 0.5), default=0.0)

    stat = {"images": len(images), "boxes": 0, "kept": 0, "lost": 0, "lost_confident": 0, "gained": 0}
    conf_diff = []
    for a, b in zip(run_all(ref_xml), run_all(xml)):
        fa, fb = a[a[:, 4] >= conf], b[b[:, 4] >= conf]
        for r in fa:
            stat["boxes"] += 1
            score = best_conf(fb, r)
            if score >= conf:
                stat["kept"] += 1
                conf_diff.append(abs(float(r[4]) - score))
            else:
                stat["lost"] += 1
                stat["lost_confident"] += int(float(r[4]) >= 0.5)
        stat["gained"] += sum(best_conf(fa, r) < conf for r in fb)
    stat["kept_share"] = stat["kept"] / stat["boxes"] if stat["boxes"] else 1.0
    stat["conf_diff"] = float(np.mean(conf_diff)) if conf_diff else 0.0
    return stat


def bench_callable(fn, warmup=5, iters=15):
    for _ in range(warmup):
        out = fn()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        out = fn()
        samples.append((time.perf_counter() - start) * 1e3)
    return out, statistics.median(samples)


def sample_input(imgsz):
    """优先取验证集里的一张真实图（有高置信度目标框），找不到则用固定随机图。"""
    import cv2
    for folder in (ARTIFACTS.parent / "dataset" / "valid" / "images",
                   ARTIFACTS.parent / "dataset" / "val" / "images",
                   ARTIFACTS.parent.parent / "yolo26-F01-prune" / "dataset" / "valid" / "images"):
        if folder.is_dir():
            images = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
            if images:
                bgr = cv2.imread(str(images[0]))
                if bgr is not None:
                    rgb = cv2.cvtColor(cv2.resize(bgr, (imgsz, imgsz)), cv2.COLOR_BGR2RGB)
                    arr = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
                    return arr, images[0].name
    rng = np.random.default_rng(0)
    return rng.random((1, 3, imgsz, imgsz), dtype=np.float32), "random(seed=0)"


def compare_outputs(ref, got, conf_threshold=0.0):
    """比对 (1, 300, 6) 端到端输出：返回 (置信度全量最大差, 非并列框坐标最大差, 类别不一致数, 参与比对的框数)。"""
    scores = ref[0, :, 4]
    # FP16 半精度（--half）下，权重舍入足以让尾部低分背景框的排序互换，
    # 全量逐槽位硬比会误报；conf_threshold>0 时只比对 conf 达标的有效框。
    mask = scores >= conf_threshold
    if not np.any(mask):
        mask[:10] = True
    conf_diff = float(np.max(np.abs(ref[0, mask, 4] - got[0, mask, 4])))
    left_gap = np.concatenate(([np.inf], np.abs(scores[:-1] - scores[1:])))
    right_gap = np.concatenate((np.abs(scores[:-1] - scores[1:]), [np.inf]))
    stable = (np.minimum(left_gap, right_gap) > 1e-5) & mask
    if not np.any(stable):
        stable = mask.copy()
    box_diff = float(np.max(np.abs(ref[0, stable, :4] - got[0, stable, :4])))
    cls_mismatch = int(np.sum(ref[0, stable, 5] != got[0, stable, 5]))
    return conf_diff, box_diff, cls_mismatch, int(np.sum(stable))


def verify_onnx(onnx_path, image, ref, conf_threshold=0.0):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    got, cpu_ms = bench_callable(lambda: sess.run(None, {input_name: image})[0])
    conf_diff, box_diff, cls_mismatch, n_checked = compare_outputs(ref, got, conf_threshold)
    return conf_diff, box_diff, cls_mismatch, n_checked, cpu_ms, tuple(got.shape)


def verify_openvino(xml_path, image, ref, conf_threshold=0.0):
    import openvino as ov
    core = ov.Core()
    # 支持 AVX-512 BF16 的 CPU 上 OpenVINO 默认会用 bf16 计算加速，额外引入 ~1e-2 偏差；
    # 这里固定 f32 计算精度，让校验只反映“导出模型本身”与 PyTorch 的偏差（树莓派 4B 也没有 bf16）。
    compiled = core.compile_model(str(xml_path), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    out_port = compiled.outputs[0]
    got, cpu_ms = bench_callable(lambda: compiled([image])[out_port])
    conf_diff, box_diff, cls_mismatch, n_checked = compare_outputs(ref, got, conf_threshold)
    return conf_diff, box_diff, cls_mismatch, n_checked, cpu_ms, tuple(got.shape)


def main():
    args = parse_args()
    imgsz = args.imgsz
    if imgsz <= 0 or imgsz % 32:
        raise SystemExit(f"--imgsz 必须是 32 的正整数倍，收到 {imgsz}")

    out_root = ARTIFACTS / "export"
    out_root.mkdir(parents=True, exist_ok=True)
    image, sample_name = sample_input(imgsz)

    print(f"===== 第 5 步 · 导出部署格式（{VARIANT}，输入 {imgsz}×{imgsz}，opset={args.opset}）=====")
    print(f"校验样本: {sample_name}")
    summary = []
    for stem, path, note in resolve_targets(args):
        if not path.is_file():
            print(f"\n[{stem}] 跳过：{path} 不存在")
            continue
        print(f"\n[{stem}] {note}\n  源权重: {path}")
        wrapper = YOLO(str(path), verbose=False)
        fused = fused_copy(wrapper.model).to("cpu").float().eval()
        params, gflops = count_params(fused), profiler_gflops(fused, imgsz=imgsz)
        del fused
        print(f"  规模: params={params:,}  GFLOPs={gflops:.2f}（融合后）")

        t = time.time()
        onnx_path = export_onnx(wrapper, out_root / f"{stem}.onnx", imgsz, args.opset,
                                simplify=not args.no_simplify)
        onnx_mb = onnx_path.stat().st_size / (1024 * 1024)
        print(f"  ONNX     已导出（{time.time() - t:.1f}s，{onnx_mb:.2f} MB）: {onnx_path}")

        t = time.time()
        ov_dir, xml_path = export_openvino_from_onnx(
            onnx_path, out_root / f"{stem}_openvino_model", stem, wrapper, imgsz, half=args.half)
        bin_mb = (ov_dir / f"{stem}.bin").stat().st_size / (1024 * 1024)
        print(f"  OpenVINO 已导出（{time.time() - t:.1f}s，weights {bin_mb:.2f} MB）: {ov_dir}")

        entry = {
            "name": stem, "note": note, "source": str(path),
            "params": params, "gflops": round(gflops, 4),
            "onnx": str(onnx_path), "onnx_mb": round(onnx_mb, 2),
            "openvino_dir": str(ov_dir), "openvino_xml": str(xml_path), "openvino_bin_mb": round(bin_mb, 2),
        }
        if not args.no_verify:
            ref = torch_reference(wrapper, image)
            # half 模式：FP16 权重舍入会打乱低分背景框的排序，只比对 conf≥0.01 的有效框并放宽容差
            conf_thr = 0.01 if args.half else 0.0
            conf_tol = 1e-2 if args.half else 1e-4
            box_tol = 2.0 if args.half else 5e-2
            mode_txt = "（FP16：conf≥0.01 有效框，容差放宽）" if args.half else ""
            o_conf, o_box, o_cls, o_n, onnx_ms, onnx_shape = verify_onnx(onnx_path, image, ref, conf_thr)
            v_conf, v_box, v_cls, v_n, ov_ms, ov_shape = verify_openvino(xml_path, image, ref, conf_thr)
            print(f"  校验 ONNX{mode_txt} : shape={onnx_shape}  conf差={o_conf:.2e}  box差={o_box:.2e} px（{o_n}框, 类别不一致={o_cls}）  CPU={onnx_ms:.1f} ms")
            print(f"  校验 OpenVINO : shape={ov_shape}  conf差={v_conf:.2e}  box差={v_box:.2e} px（{v_n}框, 类别不一致={v_cls}）  CPU={ov_ms:.1f} ms")
            entry.update(output_shape=list(onnx_shape),
                         onnx_conf_diff=o_conf, onnx_box_diff_px=o_box, onnx_cpu_ms=round(onnx_ms, 2),
                         openvino_conf_diff=v_conf, openvino_box_diff_px=v_box, openvino_cpu_ms=round(ov_ms, 2))
            if o_conf >= 1e-4 or o_box >= 5e-2 or o_cls > 0:
                raise SystemExit(f"ONNX 数值校验未通过（conf差={o_conf:.2e}, box差={o_box:.2e}, cls错={o_cls}）。")
            if v_conf >= conf_tol or v_box >= box_tol or v_cls > 0:
                raise SystemExit(f"OpenVINO 数值校验未通过（conf差={v_conf:.2e}, box差={v_box:.2e}, cls错={v_cls}）。")

        if args.int8:
            from common import resolve_data_yaml
            default_ds = (ARTIFACTS.parent / "dataset" if (ARTIFACTS.parent / "dataset").is_dir()
                          else ARTIFACTS.parent.parent / "yolo26-F01-prune" / "dataset")
            data_yaml = resolve_data_yaml(args.calib_data or default_ds, out_root)
            calib_imgs, val_imgs, float_m50, float_m95 = None, None, None, None
            entry["int8"] = []
            for scope in args.int8_scope:
                int8_stem = f"{stem}{INT8_SUFFIX[scope]}"
                if scope == "weights":
                    print(f"  开始权重 INT8 压缩（{INT8_SCOPE_NOTE[scope]}）...")
                else:
                    calib_imgs = calib_imgs or find_calib_images(args.calib_data, args.calib_samples)
                    print(f"  开始 OpenVINO INT8 量化（{scope}：{INT8_SCOPE_NOTE[scope]}，"
                          f"校准图 {len(calib_imgs)} 张）...")
                t = time.time()
                ov_int8_dir, ov_int8_xml = export_openvino_int8(
                    onnx_path, out_root / f"{int8_stem}_openvino_model", int8_stem, wrapper, imgsz,
                    calib_imgs, scope=scope)
                int8_mb = (ov_int8_dir / f"{int8_stem}.bin").stat().st_size / (1024 * 1024)
                print(f"  已导出（{time.time() - t:.1f}s，weights {int8_mb:.2f} MB，"
                      f"FakeQuantize {count_fakequantize(ov_int8_xml)} 个）: {ov_int8_dir}")
                record = {"scope": scope, "name": int8_stem, "dir": str(ov_int8_dir),
                          "xml": str(ov_int8_xml), "bin_mb": round(int8_mb, 2)}
                if not args.no_verify:
                    import openvino as ov
                    compiled_q = ov.Core().compile_model(str(ov_int8_xml), "CPU")
                    port_q = compiled_q.outputs[0]
                    _, q_ms = bench_callable(lambda: compiled_q([image])[port_q])
                    if float_m50 is None:
                        float_m50, float_m95 = eval_openvino_map(ov_dir, data_yaml, imgsz)
                    q_m50, q_m95 = eval_openvino_map(ov_int8_dir, data_yaml, imgsz)
                    print(f"  验证集 mAP（{imgsz}×{imgsz}，mAP50/mAP50-95，f32 计算）：浮点版 {float_m50:.4f}/{float_m95:.4f}"
                          f"  →  {scope} {q_m50:.4f}/{q_m95:.4f}（本机 CPU {q_ms:.1f} ms）")
                    val_imgs = val_imgs or find_split_images(args.calib_data, split="valid")
                    agree = detection_agreement(xml_path, ov_int8_xml, val_imgs, imgsz)
                    print(f"  逐框对比（{agree['images']} 张验证图，conf≥0.25，同类且 IoU≥0.5 算同一目标）："
                          f"浮点版 {agree['boxes']} 个框 → 仍检出 {agree['kept_share']:.1%}，"
                          f"跌破阈值 {agree['lost']} 个（其中有把握的 {agree['lost_confident']} 个），"
                          f"新增 {agree['gained']} 个；置信度平均差 {agree['conf_diff']:.3f}")
                    record.update(cpu_ms=round(q_ms, 2), float_map50=round(float_m50, 4),
                                  float_map50_95=round(float_m95, 4), map50=round(q_m50, 4),
                                  map50_95=round(q_m95, 4), agreement=agree)
                entry["int8"].append(record)
        summary.append(entry)

    lines = [
        f"# {VARIANT} 部署导出汇总",
        "",
        f"- 日期: {time.strftime('%Y-%m-%d %H:%M')}",
        f"- 输入: `images` float32 `(1, 3, {imgsz}, {imgsz})`，RGB，0~1 归一化",
        "- 输出: `output0` float32 `(1, 300, 6)` = `[x1, y1, x2, y2, conf, cls]`（YOLO26 端到端已解码，无需 NMS）",
        "- 类别: `0: UGV`, `1: USV`",
        "- 导出文件完全脱离 PyTorch 与本项目代码，可直接用 ONNX Runtime / OpenVINO / `YOLO('xxx.onnx')` 推理",
        "",
        "| 模型 | params | GFLOPs | ONNX 体积 | ONNX conf/box 差 | ONNX CPU ms | OpenVINO conf/box 差 | OpenVINO CPU ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| `{row['name']}`（{row['note']}） | {row['params']:,} | {row['gflops']:.2f} "
            f"| {row['onnx_mb']:.2f} MB | {row.get('onnx_conf_diff', float('nan')):.1e} / {row.get('onnx_box_diff_px', float('nan')):.1e}px "
            f"| {row.get('onnx_cpu_ms', float('nan')):.1f} "
            f"| {row.get('openvino_conf_diff', float('nan')):.1e} / {row.get('openvino_box_diff_px', float('nan')):.1e}px "
            f"| {row.get('openvino_cpu_ms', float('nan')):.1f} |")
    quant_rows = [rec for row in summary for rec in row.get("int8", [])]
    if quant_rows:
        lines += [
            "",
            "## OpenVINO INT8 量化对比（NNCF，验证集实测，f32 计算）",
            "",
            "量化范围：`weights` = 仅权重压 INT8、激活保持 FP32（**树莓派 4B 等 ARMv8.0 设备首选**）；"
            "`conv` = 卷积 INT8，MatMul/Interpolate/Gather/深度卷积等保持高精度；`safe` = 最保守；"
            "`mixed` = 全图混合精度（仅 x86；树莓派 4B 的 ARM64 CPU 插件 `compile_model` 会失败）。",
            "",
            "“逐框仍检出” = 浮点版 conf≥0.25 的检测框中，量化版仍能检出（同类且 IoU≥0.5）的比例；"
            "“有把握框丢失” = 其中浮点版 conf≥0.5 却在量化版跌破 0.25 的个数。验证集不大时 mAP 噪声约 ±1%，"
            "这两个指标是确定性的，更适合判断量化损伤。",
            "",
            "| 模型 | 量化范围 | 权重体积 | 量化版 CPU ms | 浮点版 mAP50 / 50–95 | 量化版 mAP50 / 50–95 | 逐框仍检出 | 有把握框丢失 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for rec in quant_rows:
            agree = rec.get("agreement", {})
            lines.append(
                f"| `{rec['name']}` | {rec['scope']} | {rec['bin_mb']:.2f} MB "
                f"| {rec.get('cpu_ms', float('nan')):.1f} "
                f"| {rec.get('float_map50', float('nan')):.4f} / {rec.get('float_map50_95', float('nan')):.4f} "
                f"| {rec.get('map50', float('nan')):.4f} / {rec.get('map50_95', float('nan')):.4f} "
                f"| {agree.get('kept_share', float('nan')):.1%} | {agree.get('lost_confident', '—')} |")
    (out_root / "export_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_root / "export_manifest.json").write_text(
        json.dumps({"variant": VARIANT, "imgsz": imgsz, "opset": args.opset, "half": args.half,
                    "sample": sample_name, "models": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\n全部导出文件位于: {out_root}")
    print(f"导出报告: {out_root / 'export_report.md'}")


if __name__ == "__main__":
    main()
