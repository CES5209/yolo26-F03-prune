# yolo26-F03-prune · F03（YOLO26n + 末端 ViT + 末端 Mamba）结构化通道剪枝

对 **F03（YOLO26n + `L19→PooledViT→L23[P4]` + `L22→Mamba→L23[P5]`）** 执行完整结构化剪枝流水线：
**稠密训练 → 稀疏化微调 → 结构化通道剪枝 → 微调恢复 → 汇总评估**。

本项目已**完全自包含**：F03 自定义网络层（`Phase4Detector`、`PooledViT`、`ResidualSS2D`）与基础训练配置均已打包在 `vendor/` 目录中，可直接独立打包发给别人复现。

---

## 一、环境搭建（推荐 Python 3.10 – 3.12，不锁死 PyTorch 版本）

**关键顺序：先按自己的显卡 / CUDA 安装 PyTorch，再装 `requirements.txt`**。

### 方式 1：Python 原生 `venv`（Windows PowerShell）

```powershell
cd yolo26-F03-prune
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 按本机显卡安装 PyTorch（不锁死版本，可到 https://pytorch.org/get-started/locally/ 查对应命令）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 安装其余依赖
pip install -r requirements.txt
```

### 方式 2：Conda

```bash
cd yolo26-F03-prune
conda create -n f03-prune python=3.11 -y
conda activate f03-prune
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

> ⚠️ 注意：`ultralytics` 请使用 `8.4.14`（避开存在 YOLO26 分类损失缺陷的 `8.4.0`）。PyTorch 2.x 任意匹配版本均可。

---

## 二、数据集与初始权重

- **数据集**：放到项目根目录下的 **`dataset/`** 文件夹即可（也可通过 `--data <路径>` 指定别的位置，例如直接复用 `..\yolo26-F01-prune\dataset`）。
- **官方 `yolo26n.pt`**：首次运行第 0 步时自动下载到 `weights/yolo26n.pt` 并校验 SHA-256。

---

## 三、完整运行命令

激活虚拟环境后，在 `yolo26-F03-prune` 根目录依次执行：

```bash
# 第 0 步 · 从头训练稠密 F03 基线（默认 100 轮，自动保存为 artifacts/f03_dense.pt）
python 00_train_f03.py --device 0

# 第 1 步 · 稀疏化微调（默认 50 轮，解耦近端 L1，--l1-lambda 0.12）
python 01_sparsify.py --device 0

# 第 2 步 · 结构化通道剪枝（默认剪 25%，自动做双精度掩码等价性检验）
python 02_prune.py --ratio 0.25

# 第 3 步 · 剪枝后微调恢复精度（默认 50 轮，可按需加大如 --epochs 100）
python 03_finetune.py --device 0

# 第 4 步 · 汇总对比（输出到 artifacts/04_report.md）
python 04_evaluate.py --device 0

# 第 5 步 · 导出部署格式（ONNX + OpenVINO，自动数值校验，输出到 artifacts/export/）
python 05_export.py --models pruned --int8   # 推荐边缘部署：剪枝版 + INT8 量化（详见下节）
# python 05_export.py                        # 或导出 dense + pruned 两份的 ONNX 与 FP32 OpenVINO
```

### 第 5 步 · 导出部署格式（ONNX / OpenVINO / INT8 量化）

`05_export.py` 把训练好的权重转成**完全脱离 PyTorch 与本项目代码**的部署文件，全部落在
`artifacts/export/`，并自动用验证集真实图片做三端数值一致性校验（PyTorch vs ONNX Runtime vs OpenVINO），
校验不通过会直接报错，避免把坏模型带到部署现场。

导出依赖不在 `requirements.txt` 默认清单里，用到时先安装：
`pip install onnx onnxscript onnxslim onnxruntime openvino`

```bash
python 05_export.py                         # 导出 dense + pruned 两份的 .onnx 与 FP32 OpenVINO
python 05_export.py --models pruned         # 只导出剪枝版
python 05_export.py --models pruned --half  # OpenVINO 权重存成 FP16（体积减半）
python 05_export.py --models pruned --int8  # 额外导出 OpenVINO INT8 量化版（NNCF 校准 + 验证集实测 mAP 对比）
```

- **INT8 量化（`--int8`，范围用 `--int8-scope` 选择，可多选，默认 `weights conv` 两种都导）**：
  校准默认取 `dataset/train` 的 300 张图（`--calib-samples` 可调，`--calib-data` 可指定其他数据集）；
  量化后自动在验证集实测 mAP（固定 f32 计算）并做**逐框一致性对比**，全部写入 `export_report.md`。
  - `weights`（输出 `*_w8_openvino_model`）：仅把权重压成 INT8、激活保持 FP32，不插 FakeQuantize，
    图结构与浮点版相同——**树莓派 4B 等 ARMv8.0 设备首选**（实测：mAP50 0.7849 vs 浮点 0.7927，
    逐框仍检出 98.1%、conf≥0.5 的检测零丢失，权重 7.08 MB → 2.07 MB）；
  - `conv`（输出 `*_int8_openvino_model`）：卷积做 INT8，MatMul/Interpolate/Gather/深度卷积等
    ARM64 支持薄弱的算子保持高精度（实测：mAP50 0.7833，逐框仍检出 95.8%，有把握的检测丢 4 个）；
  - `safe`（输出 `*_int8_safe_openvino_model`）：只量化普通卷积及其周边加/乘/拼接，最后手段；
  - `mixed`（输出 `*_int8_mixed_openvino_model`）：全图混合精度，**仅 x86 可用**。
  - ⚠️ 背景：树莓派 4B（Cortex-A72，无 sdot/udot 指令）的 OpenVINO ARM64 CPU 插件对全图混合量化
    会在 `compile_model` 阶段报 `object is not initialized`，**不要把 mixed 版拷到树莓派**；
    且 4B 没有 INT8 加速指令，量化的收益主要来自权重内存占用下降，提速幅度需上板实测。
- **部署文件长什么样**：ONNX 是单个 `.onnx` 文件；OpenVINO 是一个文件夹（`.xml` 结构 + `.bin` 权重 +
  `metadata.yaml` 元数据），**部署时整个文件夹一起拷**。
- **推理接口**：输入 `images` float32 `(1, 3, 640, 640)`，RGB，像素除以 255 归一化到 0~1；
  输出 `output0` float32 `(1, 300, 6)` = `[x1, y1, x2, y2, conf, cls]`——YOLO26 端到端已解码，
  **无需 NMS**；类别 `0=UGV`，`1=USV`。
- **加载方式**：`YOLO("xxx.onnx")` / `YOLO("xxx_openvino_model/")`，或纯 `onnxruntime` 读 `.onnx`、
  纯 `openvino` 读文件夹里的 `.xml`。树莓派 4B 等边缘 CPU 推荐用 INT8 版。
- **部署到 OpenVINO 加速棒（Intel NCS2）**：NCS2（MYRIAD 插件）只跑 FP16、不支持 INT8、仅 batch=1。
  ⚠️ 版本配对（2026-12-04 查实）：**MYRIAD 插件在 OpenVINO 2022.1 被官方整体移除**，
  全链（本机转换 + 板端 runtime）只能用 **2021.4.2 LTS**；MO 版本决定 IR 版本
  （2020.x→IR v7、2021.x→IR v10、2022.x→IR v11），IR 版本不能高于板端 runtime。
  ⚠️ **F03 暂时上不了 NCS2**：2021.4.2 MO 最高只认 ONNX opset 13，而 F03 的 ViT 分支导出需要
  opset≥14（opset13 报 `scaled_dot_product_attention` 不支持）；要上棒需把 ViT 分支手工改写成
  matmul+softmax 以降到 opset 13（工作量较大，暂缓）。**NCS2 主力用 F01 项目**
  （`yolo26-F01-prune`，`f01_pruned_opset13.onnx` 可直接转 IR v10，完整命令见该项目 README）。
  F03 的退路：树莓派 4B CPU 的 W8 版 `f03_pruned_w8_openvino_model/`（同样能满足 5 FPS 目标）。

### 快速冒烟自检（几分钟验证 F03 整条代码链路）

```bash
python 00_train_f03.py --batches 3 --device 0
python 01_sparsify.py --input coco --batches 3 --device 0
python 02_prune.py --input coco --ratio 0.25
python 03_finetune.py --batches 3 --device 0
python 04_evaluate.py --device 0
```

---

## 四、F03 与 F01 的关键差异（剪枝保护层）

F03 在 F01（`L22 → Mamba → L23[P5]`）的基础上，在 **P4 分支额外加了一条 `L19 → PooledViT → L23[P4]`**。因此保护层扩展为 4 层（见 `common.PROTECTED_LAYERS = (10, 19, 22, 23)`）：

| 部分 | 处理 | 原因 |
|---|---|---|
| 原生 L0–L21（除 L10、L19） | 剪输出通道 | 计算量大头 |
| L10 C2PSA | 输出通道不剪 | 注意力头数与通道数耦合 |
| **L19** | **输出通道不剪（F03 新增保护）** | 输出同时接末端 `PooledViT` 分支和检测头 P4 输入 |
| L22 | 输出通道不剪 | 输出同时接末端 `ResidualSS2D`（Mamba）分支和检测头 P5 输入 |
| L23 检测头 + ViT + Mamba | 输出通道不剪 | 两条融合分支与检测头整体保护 |

其余超参覆盖（`hparams.yaml`，默认 `batch: 16, workers: 4`）、双精度掩码等价性检验（`verify.py`）与曲线自动绘图（`curves.py`）与 F01 剪枝项目保持一致。

---

## 五、目录结构

```text
yolo26-F03-prune/
├── requirements.txt       # 依赖清单（不锁死 PyTorch 版本）
├── hparams.yaml           # 超参覆盖（默认 batch=16, workers=4；显存不够改 batch=8 或 4）
├── common.py              # 共享基础：环境初始化、F03 构建（保护层 10/19/22/23）、训练器、统计工具
├── pruning.py             # torch-pruning 适配（兼容 PyTorch 2.x + C3k2；剪完同步 C3k2 的 .c 属性以支持导出）
├── verify.py              # 掩码等价性检验：双精度逐层验证剪枝耦合完全正确
├── curves.py              # 训练曲线自动绘图
├── plot_curves.py         # 随时重绘曲线并打印文字摘要
├── 00_train_f03.py        # 第 0 步：训练稠密 F03
├── 01_sparsify.py         # 第 1 步：稀疏化微调（解耦近端 L1）
├── 02_prune.py            # 第 2 步：结构化通道剪枝
├── 03_finetune.py         # 第 3 步：剪枝后微调
├── 04_evaluate.py         # 第 4 步：汇总评估
├── 05_export.py           # 第 5 步：导出 ONNX / OpenVINO / INT8（含三端数值校验）
├── vendor/                # 内置的 F03 自定义层与基础配置（无需外部仓库）
├── weights/               # 存放官方 yolo26n.pt（首次自动下载）
├── dataset/               # 放入你的 YOLO 数据集
└── artifacts/             # 全部运行产物（自动生成）
    ├── 00_f03/            # 第 0 步权重、指标与曲线
    ├── f03_dense.pt       # 稠密 F03 权重（第 1/2 步默认输入）
    ├── 01_sparsify/       # 第 1 步稀疏化权重与统计
    ├── 02_pruned/         # pruned.pt、prune_report.md、prune_stats.json
    ├── 03_finetune/       # 第 3 步微调后最终权重与曲线
    ├── 04_report.md       # 汇总对比表
    └── export/            # 第 5 步部署文件：*.onnx、*_openvino_model/、*_int8_openvino_model/、export_report.md
```
