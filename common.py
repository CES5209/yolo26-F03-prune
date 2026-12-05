# -*- coding: utf-8 -*-
r"""yolo26-F03-prune 共享基础：环境初始化、F03 构建与查找、协议超参、统计工具、训练器子类。

本项目完全自包含：F03 的模型定义（YOLO26n + L19→ViT→L23[P4] + L22→Mamba→L23[P5]）与基础训练超参
已打包在 vendor/ 下，无需依赖外部仓库。按 README 创建虚拟环境、安装与本机显卡匹配的 PyTorch
以及 requirements.txt 即可复现。
"""
from pathlib import Path
import copy
import csv
import hashlib
import json
import os
import statistics
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---- 路径（先设好 sys.path，再做其余导入）----
PROJECT = Path(__file__).resolve().parent                    # 本项目根目录
ARTIFACTS = PROJECT / "artifacts"                             # 本项目全部产物
VENDOR = PROJECT / "vendor"                                   # 打包的 F03 模型定义与基础配置
if not (VENDOR / "models" / "phase4_layers.py").is_file():
    raise FileNotFoundError(f"找不到内置模型定义目录：{VENDOR}")
sys.path.insert(0, str(VENDOR))                               # models.phase4_layers、fusion 包


def prepare_environment():
    """初始化 ultralytics 运行环境（必须在 import ultralytics 之前调用）。

    缓存与配置目录都指到本项目 artifacts/cache 下，不污染用户主目录。
    默认开启 cuDNN 以正常利用 GPU 加速；如需严格逐位确定性，可在运行前设 YOLO_DISABLE_CUDNN=1。
    """
    for key, relative in {"YOLO_CONFIG_DIR": "cache/config", "MPLCONFIGDIR": "cache/matplotlib",
                          "TORCH_HOME": "cache/torch", "TEMP": "cache/tmp", "TMP": "cache/tmp"}.items():
        path = ARTIFACTS / relative
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(YOLO_AUTOINSTALL="false", MPLBACKEND="Agg",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8")
    from ultralytics import utils
    settings = {k: False for k, v in utils.SETTINGS.items() if isinstance(v, bool)}
    for key, relative in {"datasets_dir": "cache/datasets", "weights_dir": "cache/weights",
                          "runs_dir": "cache/runs"}.items():
        path = ARTIFACTS / relative
        path.mkdir(parents=True, exist_ok=True)
        settings[key] = str(path)
    utils.SETTINGS.update(settings)
    utils.DATASETS_DIR, utils.WEIGHTS_DIR, utils.RUNS_DIR = (Path(settings[k]) for k in
                                                            ("datasets_dir", "weights_dir", "runs_dir"))


prepare_environment()

import torch  # noqa: E402
import yaml  # noqa: E402
from torch import nn  # noqa: E402
import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator  # noqa: E402
from models import phase4_layers as p4l  # noqa: E402

# ---- ultralytics 版本提示（不锁死 PyTorch 版本，但必须避开存在 E2E 损失缺陷的 8.4.0）----
EXPECTED_ULTRALYTICS = "8.4.14"
if ultralytics.__version__ == "8.4.0":
    raise SystemExit(
        "当前 ultralytics 为 8.4.0，该版本的 YOLO26 端到端分类损失存在缺陷会导致训练瘫痪。\n"
        f"请在虚拟环境中执行：pip install ultralytics=={EXPECTED_ULTRALYTICS}")
if ultralytics.__version__ != EXPECTED_ULTRALYTICS:
    print(f"提示：当前 ultralytics 为 {ultralytics.__version__}（推荐 {EXPECTED_ULTRALYTICS}）；"
          f"若结果异常请安装 ultralytics=={EXPECTED_ULTRALYTICS}。")
print(f"环境: PyTorch {torch.__version__} | ultralytics {ultralytics.__version__}")

p4l.register()  # 注册 F01–F09 变体；构建 F03 前必须调用

import curves  # noqa: E402  训练曲线：每轮结束后自动画图

if os.environ.get("YOLO_DISABLE_CUDNN") == "1":
    torch.backends.cudnn.enabled = False

# ---- 常量 ----
VARIANT = "F03"
IMGSZ = 640
DEFAULT_DATA = PROJECT / "dataset"                                   # 默认数据集位置
TRAIN_CONFIG = VENDOR / "configs" / "train.yaml"                     # 基础训练超参（可用 hparams.yaml 覆盖）
COCO_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
COCO_WEIGHTS = PROJECT / "weights" / "yolo26n.pt"                    # 官方 COCO 预训练权重（缺失时自动下载）
COCO_SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
DENSE_F03 = ARTIFACTS / "f03_dense.pt"                               # 第 0 步训练出的稠密 F03
_LEGACY_DRIVERLESS = PROJECT.parent / "yolo26-vit-driverless-vehicle"
F03_STUDIES = _LEGACY_DRIVERLESS / "training/artifacts/studies"

# F03 剪枝/稀疏化的作用范围是原生 0–21 层；下面四层内部的卷积一律不剪：
#   L10 C2PSA —— 注意力头数与通道数耦合，剪通道可能破坏整除关系；
#   L19       —— 输出同时接末端 PooledViT 分支（V_HEAD: L19→L23[P4]）和检测头 P4 输入；
#   L22       —— 输出同时接末端 Mamba 分支（M_END: L22→L23[P5]）和检测头 P5 输入；
#   L23 检测头 —— 含 ViT + Mamba 两条融合分支（input_branches），输出宽度由类别数与协议决定。
# 它们的“输入”通道数仍会随上游一起减少（否则形状对不上），这是正常的。
PROTECTED_LAYERS = (10, 19, 22, 23)


def ensure_coco_weights():
    """获取官方 yolo26n.pt：优先用本项目 weights/，其次本地旧目录，都没有则自动下载。"""
    if COCO_WEIGHTS.is_file():
        return COCO_WEIGHTS
    legacy = _LEGACY_DRIVERLESS / "training/artifacts/weights/yolo26n.pt"
    if legacy.is_file():
        return legacy
    COCO_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    print(f"未找到本地 yolo26n.pt，正在从官方发布页下载到 {COCO_WEIGHTS} ...")
    try:
        torch.hub.download_url_to_file(COCO_URL, str(COCO_WEIGHTS), hash_prefix=COCO_SHA256[:8])
    except Exception as exc:
        COCO_WEIGHTS.unlink(missing_ok=True)
        raise SystemExit(
            f"自动下载 yolo26n.pt 失败：{exc}\n"
            f"请手动下载 {COCO_URL} 并放到 {COCO_WEIGHTS}") from exc
    return COCO_WEIGHTS


# ---- F03 构建与查找 ----
def f03_config():
    """F03 的结构定义：L19 → PooledViT → L23[P4] + L22 → ResidualSS2D(Mamba) → L23[P5]。"""
    return p4l.definitions()[VARIANT]


def sha256(path):
    """文件的 SHA-256，用来确认初始化权重是同一份。"""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_init_weights(path, expected, what):
    """校验初始化权重文件的 SHA-256；不是同一份文件就停下，避免实验从不同的起点开始。"""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"找不到{what}：{path}")
    actual = sha256(path)
    if actual != expected:
        raise SystemExit(f"{what}不是预期的那一份：{path}\n  实际 SHA-256 {actual}\n  预期 SHA-256 {expected}")
    print(f"{what}: {path}\n  SHA-256 {actual}（已校验）")
    return path


def weights_digest(model, exclude=()):
    """模型全部权重的哈希（state_dict 的键 + 张量内容），用来确认两次运行的起点是否相同。"""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if any(key in name for key in exclude):
            continue
        digest.update(name.encode())
        digest.update(tensor.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def build_f03_initialization():
    """构建 F03 的初始权重（与第四轮 F03 相同路径）：

    1. 按 80 类构建 F03，并把官方 COCO 权重 yolo26n.pt 迁移进去；
    2. 再重建成 2 类模型：能迁移的张量照搬，分类头（80 类 → 2 类）和融合分支按 seed=0 初始化。
    """
    from fusion import models as legacy
    coco_weights = verify_init_weights(ensure_coco_weights(), COCO_SHA256, "F03 的初始化权重（官方 yolo26n.pt）")
    wrapper, _ = legacy.build_model(VARIANT, seed=0, yolo_weights=coco_weights, architecture=f03_config())
    cfg = copy.deepcopy(wrapper.model.yaml)
    cfg.update(fusion_variant=VARIANT, fusion_seed=0, fusion_deterministic=True)
    model = p4l.make_detector(cfg, nc=2, weights=wrapper.model).float().eval()
    print(f"F03 训练起点的权重哈希: {weights_digest(model)}")
    return model


def find_f03_checkpoint():
    """查找已训练好的稠密 F03：优先本项目第 0 步产物，其次本地旧目录（若存在）；都没有返回 None。"""
    if DENSE_F03.is_file():
        return DENSE_F03
    if not F03_STUDIES.is_dir():
        return None
    runs = F03_STUDIES.glob(f"*/phase4_n/{VARIANT}/attempt_*/run.json")
    for run_file in sorted(runs, key=lambda p: int(p.parent.name.split("_")[-1])):
        try:
            status = yaml.safe_load(run_file.read_text(encoding="utf-8")).get("status")
        except Exception:
            continue
        best = run_file.parent / "weights" / "best.pt"
        if status == "completed" and best.is_file():
            return best
    return None


def load_yolo_model(path):
    """载入 ultralytics 格式的检查点，返回模型模块。"""
    return YOLO(str(path), verbose=False).model.float().eval()


def resolve_f03_input(path):
    """把 --input 参数解析成 (模型, 来源说明)。三种取法：coco / 指定路径 / 自动查找。"""
    if path == "coco":
        return build_f03_initialization(), "官方初始化权重（未在目标数据集上训练，仅供流程自检，无实验意义）"
    if path:
        return load_yolo_model(Path(path)), str(Path(path))
    found = find_f03_checkpoint()
    if found is None:
        raise SystemExit(
            "没有找到已训练好的稠密 F03。请先运行本项目的第 0 步：\n"
            "  python 00_train_f03.py --device 0\n"
            "（--input coco 仅做流程自检；--input <best.pt> 可指定其它 F03 权重）")
    return load_yolo_model(found), str(found)


# ---- 训练协议 ----
HPARAMS = PROJECT / "hparams.yaml"     # 可选：在这里写 train.yaml 的同名项来覆盖（调超参用）


def protocol_params(**overrides):
    """读取 vendor/configs/train.yaml 的完整超参，应用 hparams.yaml 和命令行覆盖项，返回可直接传给 YOLO.train() 的字典。"""
    params = yaml.safe_load(TRAIN_CONFIG.read_text(encoding="utf-8-sig"))
    local = yaml.safe_load(HPARAMS.read_text(encoding="utf-8")) if HPARAMS.is_file() else None
    for key, value in (local or {}).items():
        if key not in params:
            raise KeyError(f"hparams.yaml 里的 {key} 不是 train.yaml 的超参，不能覆盖")
        params[key] = value
    overridden = sorted((local or {}))
    for key, value in overrides.items():
        if value is None:
            continue
        if key not in params:
            raise KeyError(f"train.yaml 里没有这个键，不能覆盖：{key}")
        params[key] = value
        overridden.append(key)
    if overridden:
        shown = ", ".join(f"{key}={params[key]}" for key in sorted(set(overridden)))
        print(f"训练超参覆盖（相对 vendor/configs/train.yaml）：{shown}")
    return params


def training_wrapper(model):
    """把模型对象挂到 YOLO 包装器上。"""
    wrapper = YOLO("yolo26n.yaml", task="detect", verbose=False)
    wrapper.model = model
    wrapper.ckpt = {"model": model}
    return wrapper


class SmokeComplete(Exception):
    """冒烟模式：跑满指定数量的 batch 后主动结束训练。"""


def _read_data_spec(source):
    """从数据集目录或 data.yaml 路径读出配置，返回 (spec, root, yaml 所在目录)。"""
    if source.suffix.lower() in (".yaml", ".yml"):
        if not source.is_file():
            raise SystemExit(f"找不到数据配置文件：{source}")
        spec = dict(yaml.safe_load(source.read_text(encoding="utf-8-sig")) or {})
        root = Path(spec.get("path") or source.parent)
        if not root.is_absolute():
            root = (source.parent / root).resolve()
        if not root.is_dir():
            print(f"提示：{source} 里的 path 指向的 {root} 不存在，改用 {source.parent.resolve()}")
            root = source.parent.resolve()
        return spec, root, source.parent

    if not source.is_dir():
        raise SystemExit(f"找不到数据集：{source}\n"
                         f"把数据集文件夹放到 {DEFAULT_DATA}，或用 --data 指定别的位置。")
    data_yaml = source / "data.yaml"
    if data_yaml.is_file():
        spec = dict(yaml.safe_load(data_yaml.read_text(encoding="utf-8-sig")) or {})
        if spec.get("path") and Path(str(spec["path"])).resolve() != source.resolve():
            print(f"提示：data.yaml 里的 path 是 {spec['path']}，以实际位置 {source} 为准。")
        return spec, source.resolve(), source

    train = next((name for name in ("train/images", "train") if (source / name).is_dir()), None)
    val = next((name for name in ("valid/images", "valid", "val/images", "val") if (source / name).is_dir()), None)
    if train is None or val is None:
        raise SystemExit(f"{source} 里没有找到 train/valid 目录结构，也没有 data.yaml，无法使用。")
    print(f"{source} 里没有 data.yaml，已按目录结构自动生成配置（train={train}，val={val}，"
          f"2 类：UGV/USV；类别不同的话请自己放一个 data.yaml）。")
    return {"train": train, "val": val, "nc": 2, "names": ["UGV", "USV"]}, source.resolve(), source


def resolve_data_yaml(data, out_dir):
    """整理数据配置，返回可直接交给 ultralytics 的 yaml 路径（写到 out_dir/data.yaml）。"""
    source = Path(data) if data else DEFAULT_DATA
    spec, root, yaml_dir = _read_data_spec(source)
    spec["path"] = str(root)

    exclusions = spec.pop("train_exclusions", None)
    if exclusions:
        manifest = yaml_dir / exclusions
        if manifest.is_file():
            with manifest.open(encoding="utf-8-sig", newline="") as stream:
                excluded = {str((root / row["train_image"]).resolve()).lower() for row in csv.DictReader(stream)}
            images = sorted(p for p in (root / spec["train"]).iterdir()
                            if p.is_file() and str(p.resolve()).lower() not in excluded)
            listing = out_dir / "train_images.txt"
            listing.parent.mkdir(parents=True, exist_ok=True)
            listing.write_text("\n".join(p.resolve().as_posix() for p in images) + "\n", encoding="utf-8")
            spec["train"] = str(listing)
            print(f"训练集按排除清单 {exclusions} 剔除 {len(excluded)} 张图，剩余 {len(images)} 张。")
        else:
            print(f"提示：排除清单 {manifest} 不存在，跳过剔除（不剔除任何训练图）。")

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "data.yaml"
    target.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return target


def run_training(wrapper, out_dir, trainer_factory, params, data, batches=None):
    """跑一轮训练，ultralytics 的输出落在 out_dir 下，返回 best.pt（冒烟模式返回 last.pt）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    if batches is not None:
        seen = [0]

        def stop(trainer):
            seen[0] += 1
            if seen[0] >= batches:
                trainer.save_model()
                raise SmokeComplete
        wrapper.add_callback("on_train_batch_end", stop)
    try:
        wrapper.train(data=str(data), trainer=trainer_factory,
                      project=str(out_dir.parent), name=out_dir.name, save_dir=str(out_dir),
                      exist_ok=True, **params)
    except SmokeComplete:
        print(f"冒烟模式：已跑满 {batches} 个 batch，提前结束。")
        return out_dir / "weights" / "last.pt"
    return out_dir / "weights" / "best.pt"


def evaluation_settings(imgsz=640, batch=4, device="0", split="val"):
    return dict(imgsz=imgsz, batch=batch, device=device, split=split, conf=0.001, iou=0.7,
                max_det=300, half=False, rect=True, workers=0, plots=False, save_json=False,
                save_txt=False, augment=False, verbose=False)


def metrics_dict(metrics):
    metric_names = ("precision", "recall", "map50", "map50_95")
    index = {int(c): i for i, c in enumerate(metrics.box.ap_class_index)}
    counts = metrics.nt_per_class
    names = dict(enumerate(metrics.names)) if isinstance(metrics.names, list) else metrics.names
    per_class = {}
    for cls, name in names.items():
        instances = int(counts[cls]) if len(counts) > cls else 0
        values = metrics.box.class_result(index[cls]) if cls in index and instances else [None] * 4
        per_class[name] = {**dict(zip(metric_names, (float(v) if v is not None else None for v in values))),
                           "instances": instances}
    overall = dict(zip(metric_names, map(float, metrics.box.mean_results()))) if sum(counts) else dict.fromkeys(metric_names)
    return {"overall": overall, "per_class": per_class,
            "inference_ms_per_image": getattr(metrics, "speed", {}).get("inference")}


def validate_checkpoint(model, out_dir, params, data):
    """用统一验证设置复评，返回 metrics_dict 字典（overall / per_class）。"""
    if isinstance(model, YOLO):
        wrapper = model
    elif isinstance(model, (str, Path)):
        wrapper = YOLO(model, verbose=False)
    else:
        wrapper = training_wrapper(model)
    settings = evaluation_settings(params["imgsz"], params["batch"], str(params["device"]))
    metrics = wrapper.val(data=str(data), validator=DetectionValidator,
                          project=str(out_dir), name="best_validation", exist_ok=True, **settings)
    return metrics_dict(metrics)


# ---- 稀疏化/剪枝的作用范围 ----
def bn_modules(model):
    """收集参与稀疏化的 BatchNorm：原生 0–21 层（跳过 PROTECTED_LAYERS）。"""
    kept = []
    for index, layer in enumerate(model.model):
        if index in PROTECTED_LAYERS:
            continue
        kept += [m for m in layer.modules() if isinstance(m, nn.BatchNorm2d)]
    return kept


def protected_leaf_layers(model):
    """保护层内部的所有 Conv/Linear 叶子，交给 torch-pruning 整体忽略（不剪它们的输出通道）。"""
    leaves = []
    for index in PROTECTED_LAYERS:
        for module in model.model[index].modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                leaves.append(module)
    return leaves


def sparsity_report(model):
    """BN γ 分布统计：稀疏化是否把一批通道压到了接近零、好坏差距是否拉开。"""
    gammas = torch.cat([m.weight.detach().abs().flatten().cpu() for m in bn_modules(model)])
    q25, q50, q75 = torch.quantile(gammas, torch.tensor([0.25, 0.50, 0.75])).tolist()
    return {"channels": int(gammas.numel()),
            "gamma_mean": float(gammas.mean()),
            "gamma_p25": float(q25),
            "gamma_p50": float(q50),
            "gamma_p75": float(q75),
            "near_zero_share": float((gammas < 0.01).float().mean())}


# ---- 统计工具 ----
def count_params(net):
    return sum(p.numel() for p in net.parameters())


def fused_copy(net):
    """返回融合后的副本（Conv + BN 融合，检测头切到融合推理路径）。"""
    return copy.deepcopy(net).fuse(verbose=False).eval()


def profiler_gflops(net, imgsz=IMGSZ):
    """torch.profiler 逐算子统计（卷积、矩阵乘法），最接近真实每帧计算量。传入 fused_copy(net)。"""
    from torch.profiler import profile, ProfilerActivity
    device = next(net.parameters()).device
    image = torch.zeros(1, 3, imgsz, imgsz, device=device)
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with torch.no_grad(), profile(activities=activities, with_flops=True) as prof:
        net(image)
    return sum(event.flops for event in prof.key_averages()) / 1e9


def latency_ms(net, imgsz=IMGSZ, warmup=10, iters=30):
    """单图前向延迟（本机设备，median），仅供相对比较。"""
    enabled = torch.backends.cudnn.enabled
    torch.backends.cudnn.enabled = True
    try:
        return _latency_ms(net, imgsz, warmup, iters)
    finally:
        torch.backends.cudnn.enabled = enabled


def _latency_ms(net, imgsz, warmup, iters):
    device = next(net.parameters()).device
    image = torch.zeros(1, 3, imgsz, imgsz, device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with torch.no_grad():
        for _ in range(warmup):
            net(image)
        sync()
        samples = []
        for _ in range(iters):
            start = time.perf_counter()
            net(image)
            sync()
            samples.append(time.perf_counter() - start)
    return statistics.median(samples) * 1e3


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# ---- 训练器子类 ----
class TrainerWithModel(DetectionTrainer):
    """训练“已构建好”的模型对象（稠密 F03 或剪枝后的 F03）。"""

    def __init__(self, *args, model_to_train=None, **kwargs):
        if model_to_train is None:
            raise ValueError("TrainerWithModel 需要通过 partial(model_to_train=...) 传入模型")
        self.model_to_train = model_to_train
        super().__init__(*args, **kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        return self.model_to_train

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        from copy import copy
        return DetectionValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args),
                                  _callbacks=self.callbacks)

    def _setup_train(self, *args, **kwargs):
        super()._setup_train(*args, **kwargs)
        (Path(self.save_dir) / "extra_metrics.csv").unlink(missing_ok=True)
        self._logged_epoch = 0
        self.add_callback("on_fit_epoch_end", self._on_epoch_end)

    def _epoch_extras(self):
        return None

    def _on_epoch_end(self, trainer):
        epoch = trainer.epoch + 1
        first_time = epoch != self._logged_epoch
        extras = self._epoch_extras() if first_time else None
        if extras:
            self._logged_epoch = epoch
            curves.log_epoch(trainer.save_dir, {
                "epoch": epoch, **extras,
                "map50_95": curves.last_value(curves.read_table(Path(trainer.save_dir) / "results.csv"), curves.MAP)})
        written = curves.plot_run(trainer.save_dir)
        if first_time:
            print(f"\n[曲线] 第 {epoch} 轮：{curves.describe(trainer.save_dir)}")
            if extras:
                print(f"[{curves.EXTRA_TAG}] {curves.describe_extras(trainer.save_dir)}")
        print(f"[曲线] 已更新 {', '.join(path.name for path in written)}  ← {trainer.save_dir}")


class SparseTrainer(TrainerWithModel):
    """稀疏化微调训练器：用解耦的近端 L1 软阈值收缩（Proximal L1）把冗余通道的 BN γ 压向 0。

    1. 保持模型原生 E2ELoss、卷积权重与保护层的 AdamW 超参完全不变；
    2. 仅把候选剪枝层的 BN γ 拆进独立参数组，学习率放大 bn_lr_scale 倍（默认 8×）；
    3. 每次 optimizer.step() 之后、EMA 更新之前，对候选 BN γ 做软阈值收缩：
         γ ← sign(γ) · max(|γ| - l1_lambda · lr_bn, 0)
       默认 l1_lambda=0.12，可让重要通道顶住收缩、冗余通道稳步下降。
    """

    def __init__(self, *args, l1_lambda=0.12, gammas=None, bn_lr_scale=8.0, **kwargs):
        self.l1_lambda = float(l1_lambda)
        self.bn_lr_scale = float(bn_lr_scale)
        self.gammas = list(gammas or [])
        if not self.gammas:
            raise ValueError("SparseTrainer 需要通过 partial(gammas=...) 传入 BN γ 列表")
        self._sparse_group = None
        super().__init__(*args, **kwargs)

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        optimizer = super().build_optimizer(model, name=name, lr=lr, momentum=momentum,
                                            decay=decay, iterations=iterations)
        if self.l1_lambda <= 0:
            return optimizer
        sparse_ids = {id(gamma) for gamma in self.gammas}
        bn_group = next(group for group in optimizer.param_groups if group.get("param_group") == "bn")
        sparse_params = [p for p in bn_group["params"] if id(p) in sparse_ids]
        protected_params = [p for p in bn_group["params"] if id(p) not in sparse_ids]
        if len(sparse_params) != len(self.gammas):
            raise RuntimeError(f"BN 参数匹配异常：预期 {len(self.gammas)} 组稀疏 γ，实际匹配到 {len(sparse_params)} 组")
        bn_lr = bn_group["lr"] * self.bn_lr_scale
        if protected_params:
            bn_group["params"] = protected_params
            extra = {k: v for k, v in bn_group.items() if k != "params"}
            extra.update(params=sparse_params, lr=bn_lr, param_group="bn_sparse")
            optimizer.add_param_group(extra)
            self._sparse_group = optimizer.param_groups[-1]
        else:
            bn_group["lr"] = bn_lr
            bn_group["param_group"] = "bn_sparse"
            self._sparse_group = bn_group
        return optimizer

    def _shrink_gammas(self):
        if self.l1_lambda <= 0 or self._sparse_group is None:
            return
        threshold = self.l1_lambda * self._sparse_group["lr"]
        if threshold <= 0:
            return
        with torch.no_grad():
            for gamma in self.gammas:
                gamma.copy_(gamma.sign() * (gamma.abs() - threshold).clamp_(min=0.0))

    def optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        self._shrink_gammas()
        if self.ema:
            self.ema.update(self.model)

    def _epoch_extras(self):
        return {key: value for key, value in sparsity_report(self.model).items() if key != "channels"}
